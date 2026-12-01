"""Construct one program from a model's numeric output and run it in the persistent kernel."""

import argparse
import hashlib
import json
import os
import struct
import tempfile
import time
from pathlib import Path

import kernel_adapter
from kernel import OBS, Op, Reply, Status, command

TICKET = struct.Struct("<Q16s")
EDIT_MESSAGE = "This adapter was trained to construct programs. Learned state and block edits are untrained."


def load_engine(backbone, adapter):
    if not backbone or not adapter:
        raise ValueError("creating an application requires --backbone and --adapter")
    from modeling import load_for_inference
    return load_for_inference(backbone, adapter, "native")


def empty_directory(path):
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"attempt directory must be empty: {path}")
    return path


def write_json(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(path)


def key_tape(text, steps):
    keys = [int(word.strip(), 0) for word in text.split(",")]
    steps = len(keys) if steps is None else steps
    if not 0 <= steps <= 4096 or any(k not in range(32) for k in keys):
        raise ValueError("steps must be 0..4096 and key masks 0..31")
    if len(keys) == 1:
        return keys * steps
    if len(keys) != steps:
        raise ValueError("supply one key mask or exactly one per step")
    return keys


def apply_edit(engine, session, request, folder, expected_version):
    from edit_control import generate_and_apply
    before = time.perf_counter_ns()
    record = dict(request=request, expected_version=expected_version)
    try:
        result = generate_and_apply(engine, session, request, expected_version=expected_version)
        record["result"] = result
        print(json.dumps(result))
        return result
    except Exception as exc:
        record["error"] = str(exc)
        raise
    finally:
        record["edit_ns"] = time.perf_counter_ns()-before
        with (folder / "edits.jsonl").open("a") as out:
            out.write(json.dumps(record) + "\n")


class Session:
    def __init__(self, database):
        self.store = kernel_adapter.kernel(database, preload=False)
        self.ticket = None

    def request(self, op, body=b"", version=0):
        if self.ticket is None:
            raise ValueError("create or open an application first")
        pid, cap = TICKET.unpack(self.ticket)
        reply = Reply.unpack(self.store.dispatch(command(op, pid, cap, version, body)))
        if reply.status != Status.OK:
            raise ValueError(f"kernel {op.name} returned {reply.status.name}")
        return reply

    def resume(self, ticket):
        data = ticket.read_bytes()
        if len(data) != TICKET.size:
            raise ValueError("invalid application ticket")
        old = self.ticket
        self.ticket = data
        try:
            return self.request(Op.OBSERVE)
        except ValueError:
            self.ticket = old
            raise

    def new(self, engine, prompt, args, folder):
        folder = empty_directory(folder)
        grant = (args.writable_offset, args.writable_bytes)
        row = dict(prompt=prompt, backbone=str(args.backbone), adapter=str(args.adapter),
                   initial_a=args.a, initial_b=args.b, writable_grant=list(grant),
                   max_tokens=args.max_tokens, installed=False)
        write_json(folder / "attempt.json", row)
        try:
            kernel_adapter.load_bridge()
            start = time.perf_counter_ns()
            result, = engine.generate([prompt], args.max_tokens, constrained=True)
            row["generation_wall_ns"] = time.perf_counter_ns()-start
            row["generation"] = result
            if result["stop_reason"] != "commit":
                raise ValueError(f"model stopped at {result['stop_reason']} without committing a program")
            words = result["ids"]
            captured = []
            def observe(stream, code, timings):
                captured.append((stream, code, timings))
            start = time.perf_counter_ns()
            reply = kernel_adapter.install(self.store, words, initial=struct.pack("<II", args.a, args.b),
                                           grant=grant, on_link=observe)
            row["install_ns"] = time.perf_counter_ns()-start
            if reply.status != Status.OK:
                raise ValueError(f"kernel refused installation: {reply.status.name}")
            self.ticket = TICKET.pack(reply.program, reply.body)
            ticket_file = folder / "app.ticket"
            with os.fdopen(os.open(ticket_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as ticket:
                ticket.write(self.ticket)
            stream, code, row["link"] = captured[0]
            row.update(program=reply.program, version=reply.version, installed=True,
                       stream_sha256=hashlib.sha256(stream).hexdigest(),
                       code_sha256=hashlib.sha256(code).hexdigest())
            (folder / "program.rabi").write_bytes(stream)
            (folder / "program.bin").write_bytes(code)
            return reply
        except Exception as exc:
            row["error"] = str(exc)
            raise
        finally:
            write_json(folder / "attempt.json", row)

    def read(self, region, offset, length, version=0):
        if min(offset, length) < 0 or offset + length > (65536 if region == 1 else 76800):
            raise ValueError("read outside region")
        return self.request(Op.READ, struct.pack("<HII", region, offset, length), version).body

    def pixel(self, x, y):
        if not (0 <= x < 160 and 0 <= y < 120):
            raise ValueError("pixel outside 160x120")
        return int.from_bytes(self.read(2, 4*(160*y+x), 4), "little")

    def steps(self, tape, folder):
        from PIL import Image
        frames = []
        with (folder / "frames.jsonl").open("a") as log:
            for keys in tape:
                row = dict(keys=keys)
                try:
                    prior = self.request(Op.OBSERVE)
                    start = time.perf_counter_ns()
                    reply = self.request(Op.STEP, bytes([keys]), prior.version)
                    row["step_ns"] = time.perf_counter_ns()-start
                    frame_no, observed_keys, ended, *_ = OBS.unpack(reply.body)
                    pixels = self.read(2, 0, 76800, reply.version)
                    digest = hashlib.sha256(pixels).digest()
                    if digest != reply.body[-32:] or observed_keys != keys:
                        raise RuntimeError("observation and versioned framebuffer disagree")
                    row.update(frame=frame_no, version=reply.version, status=ended,
                               arena_sha256=reply.body[-64:-32].hex(), pixel_sha256=digest.hex(),
                               pixel_0_0=int.from_bytes(pixels[:4], "little"))
                    if len(frames) < 4:
                        name = f"frame-{frame_no:06}.png"
                        Image.frombytes("RGB", (160,120), pixels, "raw", "BGRX").save(folder / name)
                        row["png"] = name
                    frames.append(row)
                    print(f"frame {frame_no}  keys {keys}  pixel(0,0) {row['pixel_0_0']:#010x}"
                          f"  version {reply.version}  status {ended}")
                    if ended:
                        break
                except Exception as exc:
                    row["error"] = str(exc)
                    raise
                finally:
                    log.write(json.dumps(row)+"\n")
                    log.flush()
        return frames


def repl(session, args):
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    engine = None
    edit_engine = None
    folder = None
    def next_folder():
        return Path(tempfile.mkdtemp(prefix="session-", dir=args.artifact_dir))
    print("Enter a request to create your first app. Commands: new REQUEST, open TICKET,"
          " step [KEYS], read OFFSET SIZE, pixel X Y, modify REQUEST, quit.")
    while True:
        try:
            line = input("reflex> ").strip()
            if not line:
                continue
            action, _, rest = line.partition(" ")
            if action in ("quit", "exit"):
                return
            if action == "open":
                reply = session.resume(Path(rest))
                folder = next_folder()
                print(f"program {reply.program}  version {reply.version}")
            elif action == "step":
                if folder is None:
                    raise ValueError("create or open an application first")
                session.steps(key_tape(rest or "0", None), folder)
            elif action == "read":
                off, size = (int(s, 0) for s in rest.split())
                print(session.read(1, off, size).hex(" "))
            elif action == "pixel":
                x, y = (int(s, 0) for s in rest.split())
                print(f"{session.pixel(x,y):#010x}")
            elif args.edit_adapter and (action in ("modify", "edit") or
                                        (session.ticket is not None and action not in ("new","patch"))):
                request = rest if action in ("modify", "edit") else line
                if session.ticket is None or not request.strip():
                    raise ValueError("open an application and supply an edit request")
                if edit_engine is None:
                    edit_engine = load_engine(args.backbone, args.edit_adapter)
                apply_edit(edit_engine, session, request, folder, args.expect_version)
            elif action == "patch" and args.edit_adapter:
                print("The state-edit adapter supports one arena word. Executable-block edits are untrained.")
            elif action in ("modify", "edit", "patch") or (session.ticket is not None and action != "new"):
                print(EDIT_MESSAGE, "Use new REQUEST to create another program.")
            else:
                prompt = rest if action == "new" else line
                if not prompt.strip():
                    raise ValueError("enter a request after new")
                if engine is None:
                    engine = load_engine(args.backbone, args.adapter)
                dest = next_folder()
                print(f"attempt {dest}")
                reply = session.new(engine, prompt, args, dest)
                folder = dest
                print(f"program {reply.program}  version {reply.version}  ticket {folder / 'app.ticket'}")
        except (ValueError, OSError, RuntimeError) as exc:
            print(exc)
        except (EOFError, KeyboardInterrupt):
            return


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prompt")
    mode.add_argument("--resume", type=Path, help="ticket for an installed application")
    p.add_argument("--backbone")
    p.add_argument("--adapter")
    p.add_argument("--edit-adapter", help="separately trained native state-edit adapter")
    p.add_argument("--edit-request", help="request one edit to the program named by --resume")
    p.add_argument("--expect-version", type=int, help="require this exact version for the requested edit")
    p.add_argument("--db", type=Path, default=Path("native-apps.sqlite"))
    p.add_argument("--artifact-dir", type=Path, default=Path(".runs/terminal"))
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--steps", type=int, help="default to the number of key masks")
    p.add_argument("--keys", default="0")
    p.add_argument("--a", type=lambda x: int(x,0), default=0)
    p.add_argument("--b", type=lambda x: int(x,0), default=0)
    p.add_argument("--writable-offset", type=int, default=0)
    p.add_argument("--writable-bytes", type=int, default=0,
                   help="arena bytes authorized for later state edits on a new program")
    args = p.parse_args(argv)
    if not (0 <= args.a <= 0xffffffff and 0 <= args.b <= 0xffffffff and 1 <= args.max_tokens <= 65536):
        p.error("A/B must fit u32 and the response budget must be 1..65536")
    if (args.writable_bytes not in (0, 4) or args.writable_offset % 4 or
            not 0 <= args.writable_offset <= args.writable_offset+args.writable_bytes <= 65536):
        p.error("grant either zero bytes or one aligned u32 in the 64 KiB arena")
    if args.resume is not None and (args.writable_offset or args.writable_bytes):
        p.error("writable grants are chosen only when creating a program")
    if args.edit_request is not None and (not args.edit_request.strip() or args.resume is None or not args.edit_adapter):
        p.error("--edit-request requires a saved --resume ticket and a separately trained --edit-adapter")
    if args.expect_version is not None and (not args.edit_adapter or not 1 <= args.expect_version < 2**63):
        p.error("--expect-version needs a positive revision and --edit-adapter")
    tape = key_tape(args.keys, args.steps)
    if args.resume is not None and not args.db.is_file():
        p.error("the saved application requires its original database")
    session = Session(args.db)
    if args.prompt is None and args.resume is None:
        repl(session, args)
        return
    dest = args.artifact_dir
    if args.prompt is not None:
        reply = session.new(load_engine(args.backbone, args.adapter), args.prompt, args, dest)
        print(f"program {reply.program}  version {reply.version}  ticket {dest / 'app.ticket'}")
    else:
        reply = session.resume(args.resume)
        empty_directory(dest)
        write_json(dest / "resume.json", dict(program=reply.program, version=reply.version,
                                              model_loaded=args.edit_request is not None))
        if args.edit_request is not None:
            result = apply_edit(load_engine(args.backbone, args.edit_adapter), session,
                                args.edit_request, dest, args.expect_version)
            if not result.get("ok"):
                raise ValueError("state command failed; see edits.jsonl")
    session.steps(tape, dest)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(str(exc))
