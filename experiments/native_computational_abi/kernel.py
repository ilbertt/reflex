"""Binary transaction interface for the local single-owner Reflex frame kernel."""
import argparse
from contextlib import closing
from dataclasses import dataclass
from enum import IntEnum
import hashlib
import hmac
import os
from pathlib import Path
import secrets
import sqlite3
import struct
import subprocess
import sys
import tempfile

from frame import FrameFault, MAX_CODE, MAX_STATE, PIXEL_BYTES, REG_NAMES, STACK_SIZE, run_worker

HERE = Path(__file__).resolve().parent
MAX_STREAM = 131078
MAX_PACKET = MAX_STREAM + MAX_STATE + 128
MAX_APPS = 32
ZERO_CAP = bytes(16)
HEADER = struct.Struct("<4sBBQ16sQI")
RESULT = struct.Struct("<4sBBQQI")
CREATE_BODY = struct.Struct("<IIIII")
OBS = struct.Struct("<IBB" + "Q" * len(REG_NAMES) + "32s32s")
SNAPSHOT = "stream,code,state,pixels,stack,frames,ended,observation"


class Op(IntEnum):
    CREATE = 1
    STEP = 2
    OBSERVE = 3
    READ = 4
    WRITE = 5
    VALIDATE_BLOCK = 6
    PATCH_BLOCK = 7
    ROLLBACK = 8
    GET_BLOCK = 9


class Status(IntEnum):
    OK = 0
    INVALID = 1
    DENIED = 2
    STALE = 3
    LIMIT = 4
    FAULT = 5
    ENDED = 6
    NO_HISTORY = 7
    UNAVAILABLE = 8


class Rejected(Exception):
    def __init__(self, status):
        self.status = status


def require(condition, status=Status.INVALID):
    if not condition:
        raise Rejected(status)


def command(op, program=0, cap=ZERO_CAP, version=0, body=b""):
    return HEADER.pack(b"RCTL", 1, op, program, cap, version, len(body)) + body


def creation(stream, *, arena=MAX_STATE, initial=b"", grant=(0, 0)):
    body = CREATE_BODY.pack(arena, *grant, len(initial), len(stream)) + initial + stream
    return command(Op.CREATE, body=body)


@dataclass(frozen=True)
class Reply:
    status: Status
    program: int
    version: int
    body: bytes

    @classmethod
    def unpack(cls, packet):
        magic, wire, status, program, version, n = RESULT.unpack_from(packet)
        if (magic, wire, n) != (b"ROBS", 1, len(packet) - RESULT.size):
            raise ValueError("invalid result packet")
        return cls(Status(status), program, version, packet[RESULT.size:])


def _encode(stream):
    require(0 < len(stream) <= MAX_STREAM, Status.LIMIT)
    with tempfile.TemporaryDirectory() as work:
        src, dst = Path(work) / "in.rabi", Path(work) / "out.bin"
        src.write_bytes(stream)
        try:
            result = subprocess.run([HERE / "target/release/reflex-encode", src, dst],
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, timeout=5, check=False)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise Rejected(Status.UNAVAILABLE) from error
        require(result.returncode == 0)
        require(dst.is_file() and 0 < dst.stat().st_size <= MAX_CODE, Status.LIMIT)
        return dst.read_bytes()


def _observation(result, frame, keys):
    return OBS.pack(frame, keys, result.status, *[result.regs[r] for r in REG_NAMES],
                    hashlib.sha256(result.state).digest(), hashlib.sha256(result.pixels).digest())


class Kernel:
    def __init__(self, path):
        self.path = Path(path)
        # sqlite otherwise inherits the user's global umask. The caller chooses
        # its own database path; the bounded guest and control packets cannot.
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA max_page_count=16384")
            db.execute("""CREATE TABLE IF NOT EXISTS apps (
                       id INTEGER PRIMARY KEY, digest BLOB NOT NULL, version INTEGER NOT NULL,
                       first INTEGER NOT NULL, extent INTEGER NOT NULL, stream BLOB NOT NULL,
                       code BLOB NOT NULL, state BLOB NOT NULL, pixels BLOB NOT NULL,
                       stack BLOB NOT NULL, frames INTEGER NOT NULL, ended INTEGER NOT NULL,
                       observation BLOB NOT NULL)""")
            db.execute(f"CREATE TABLE IF NOT EXISTS undo AS SELECT id,{SNAPSHOT} FROM apps WHERE 0")

    def connect(self):
        db = sqlite3.connect(self.path, timeout=8)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA max_page_count=16384")
        return db

    def dispatch(self, packet: bytes) -> bytes:
        try:
            require(HEADER.size <= len(packet) <= MAX_PACKET)
            magic, wire, op, program, cap, version, length = HEADER.unpack_from(packet)
            require(magic == b"RCTL" and wire == 1 and length == len(packet) - HEADER.size)
            require(program < 2**63 and version < 2**63 and op in Op._value2member_map_)
            body = packet[HEADER.size:]
            # A frame and an edit cannot race, even with separate CLI processes.
            with closing(self.connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                if op == Op.CREATE:
                    require(program == version == 0 and cap == ZERO_CAP)
                    program, version, data = self.create(db, body)
                else:
                    app = db.execute("SELECT * FROM apps WHERE id=?", (program,)).fetchone()
                    require(app and hmac.compare_digest(app["digest"], hashlib.sha256(cap).digest()),
                            Status.DENIED)
                    # Read operations allow version zero to discover the latest version.
                    reading = op in (Op.OBSERVE, Op.READ, Op.GET_BLOCK)
                    require(version == app["version"] or (reading and version == 0), Status.STALE)
                    version, data = self.apply(db, app, Op(op), body)
            status = Status.OK
        except Rejected as error:
            status, program, version, data = error.status, 0, 0, b""
        except FrameFault:
            status, program, version, data = Status.FAULT, 0, 0, b""
        except sqlite3.DatabaseError:
            status, program, version, data = Status.UNAVAILABLE, 0, 0, b""
        return RESULT.pack(b"ROBS", 1, status, program, version, len(data)) + data

    def create(self, db, body):
        require(len(body) >= CREATE_BODY.size)
        arena, first, extent, initial, n = CREATE_BODY.unpack_from(body)
        require(0 < arena <= MAX_STATE and 0 < n <= MAX_STREAM and initial <= arena, Status.LIMIT)
        require(first + extent <= arena and len(body) == CREATE_BODY.size + initial + n)
        require(db.execute("SELECT count(*) FROM apps").fetchone()[0] < MAX_APPS, Status.LIMIT)
        stream = body[-n:]
        code = _encode(stream)
        state = body[CREATE_BODY.size:CREATE_BODY.size + initial] + bytes(arena - initial)
        cap = secrets.token_bytes(16)
        row = db.execute("""INSERT INTO apps(digest,version,first,extent,stream,code,state,pixels,
                         stack,frames,ended,observation) VALUES (?,1,?,?,?,?,?,?,?,0,0,?)""",
                         (hashlib.sha256(cap).digest(), first, extent, stream, code, state,
                          bytes(PIXEL_BYTES), bytes(STACK_SIZE), b""))
        return row.lastrowid, 1, cap

    @staticmethod
    def remember(db, app):
        db.execute("DELETE FROM undo WHERE id=?", (app["id"],))
        db.execute(f"INSERT INTO undo SELECT id,{SNAPSHOT} FROM apps WHERE id=?", (app["id"],))

    def apply(self, db, app, op, body):
        program, version = app["id"], app["version"]
        if op == Op.OBSERVE:
            require(not body)
            return version, app["observation"]
        if op == Op.READ:
            require(len(body) == 10)
            region, start, size = struct.unpack("<HII", body)
            require(region in (1, 2))
            buf = app["state"] if region == 1 else app["pixels"]
            require(start + size <= len(buf))
            return version, buf[start:start + size]
        if op == Op.GET_BLOCK:
            from wire import split_blocks
            require(len(body) == 2)
            handle, = struct.unpack("<H", body)
            blocks = split_blocks(app["stream"])
            require(handle in blocks)
            return version, blocks[handle]
        if op == Op.ROLLBACK:
            require(not body)
            require(db.execute("SELECT 1 FROM undo WHERE id=?", (program,)).fetchone(), Status.NO_HISTORY)
            db.execute(f"UPDATE apps SET ({SNAPSHOT})=(SELECT {SNAPSHOT} FROM undo WHERE id=?),"
                       "version=version+1 WHERE id=?", (program, program))
            db.execute("DELETE FROM undo WHERE id=?", (program,))
            return version + 1, b""
        if op == Op.WRITE:
            require(len(body) > 6)
            region, offset = struct.unpack_from("<HI", body)
            end = offset + len(body) - 6
            require(region == 1 and app["first"] <= offset and end <= app["first"] + app["extent"],
                    Status.DENIED)
            self.remember(db, app)
            state = app["state"][:offset] + body[6:] + app["state"][end:]
            db.execute("UPDATE apps SET state=?,version=version+1 WHERE id=?", (state, program))
            return version + 1, b""

        require(not app["ended"], Status.ENDED)
        require(app["frames"] < 2**32 - 1, Status.LIMIT)
        if op == Op.STEP:
            require(len(body) == 1 and body[0] < 32)
            keys, code = body[0], app["code"]
        else:
            from wire import replace_block
            require(op in (Op.VALIDATE_BLOCK, Op.PATCH_BLOCK) and len(body) > 2)
            handle, = struct.unpack_from("<H", body)
            try:
                candidate = replace_block(app["stream"], handle, body[2:])
            except (ValueError, KeyError, struct.error) as error:
                raise Rejected(Status.INVALID) from error
            code = _encode(candidate)
            keys = 0

        tick = (app["frames"] * 1000 // 60) & 0xFFFFFFFF
        result = run_worker(code, app["state"], tick, keys, app["pixels"], app["stack"])
        obs = _observation(result, app["frames"], keys)
        if op == Op.VALIDATE_BLOCK:
            return version, obs
        if op == Op.PATCH_BLOCK:
            self.remember(db, app)
            db.execute("UPDATE apps SET stream=?,code=?,version=version+1 WHERE id=?",
                       (candidate, code, program))
            return version + 1, obs
        db.execute("""UPDATE apps SET state=?,pixels=?,stack=?,frames=frames+1,
                      observation=?,ended=?,version=version+1 WHERE id=?""",
                   (result.state, result.pixels, result.stack, obs, result.status, program))
        return version + 1, obs


def main():
    parser = argparse.ArgumentParser(description="Apply binary RCTL requests to a persistent kernel.")
    parser.add_argument("database", type=Path)
    parser.add_argument("packet", nargs="?", type=Path, help="packet file (default stdin)")
    args = parser.parse_args()
    if args.packet:
        with args.packet.open("rb") as f:
            packet = f.read(MAX_PACKET + 1)
    else:
        packet = sys.stdin.buffer.read(MAX_PACKET + 1)
    response = Kernel(args.database).dispatch(packet)
    sys.stdout.buffer.write(response)
    return int(Reply.unpack(response).status != Status.OK)


if __name__ == "__main__":
    raise SystemExit(main())
