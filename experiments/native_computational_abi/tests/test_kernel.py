import concurrent.futures
from pathlib import Path
import sqlite3
import struct
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frame import DATA, FB, PIXEL_BYTES, FrameFault, run_frame
from kernel import MAX_PACKET, MAX_STATE, Kernel, Op, Reply, Status, command, creation
import wire


def frame(code, arena=64, **kwargs):
    return run_frame(bytes.fromhex(code), bytes(arena), 16, 16, **kwargs)


@pytest.mark.parametrize("code", [
    "0f 0b",              # invalid instruction
    "cd 81",              # unknown interrupt
    "0f 05",              # system instruction has no host capability
    "f4",                 # unexpected halt
    "31 c0",              # falling into code padding
    "b8 02 00 00 00 cd 80",  # invalid frame status
    "bf 00 00 01 10 c6 07 00 31 c0 cd 80",  # RX code
    "bf 00 00 00 10 c6 07 00 31 c0 cd 80",  # read-only ABI metadata
    "bf 00 00 10 10 ff e7",                 # arena is NX
    "bf 3f 00 10 10 8b 07 31 c0 cd 80",     # read spans allocation end
    "bf 40 00 10 10 c6 07 03 31 c0 cd 80",  # write to arena padding
    "bf ff 2b 41 20 89 07 31 c0 cd 80",     # write spans final pixel byte
])
def test_guest_faults(code):
    with pytest.raises(FrameFault):
        frame(code)


def test_evaluation_contract_and_bounds():
    result = frame("31 c0 c3")
    assert result.status == 0 and result.regs["r12"] == result.regs["r13"] == 16
    assert result.regs["r15"] == FB and result.regs["r14"] == 640
    assert len(result.pixels) == PIXEL_BYTES and not any(result.pixels)
    with pytest.raises(FrameFault):
        frame("eb fe", fuel=10)
    with pytest.raises(FrameFault):
        frame("eb fe", timeout_us=1000)
    with pytest.raises(FrameFault):
        frame("c3", arena=MAX_STATE + 1)


def simple_program(end=False):
    return wire.from_symbols([wire.BLOCK, wire.HANDLE + 1, wire.OPS["mov"],
                              wire.REG32, wire.IMM, *wire.integer(int(end)),
                              wire.OPS["yield"], wire.COMMIT])


@pytest.fixture
def app(tmp_path):
    db = tmp_path / "test.db"
    kernel = Kernel(db)
    response = Reply.unpack(kernel.dispatch(creation(simple_program(), arena=64,
                                                      initial=b"abc", grant=(4, 4))))
    assert response.status == Status.OK
    return db, response.program, response.body


def dispatch(db, program, cap, op, version=0, body=b""):
    return Reply.unpack(Kernel(db).dispatch(command(op, program, cap, version, body)))


def test_capability_grant_and_restart(app):
    db, program, cap = app
    read = struct.pack("<HII", 1, 0, 8)
    assert dispatch(db, program, cap, Op.READ, body=read).body == b"abc" + bytes(5)
    assert dispatch(db, program, bytes(16), Op.READ, body=read).status == Status.DENIED
    assert dispatch(db, program, cap, Op.WRITE, 1, struct.pack("<HI", 1, 3) + b"x").status == Status.DENIED
    result = dispatch(db, program, cap, Op.WRITE, 1, struct.pack("<HI", 1, 4) + b"test")
    assert result.version == 2
    assert dispatch(db, program, cap, Op.ROLLBACK, 1).status == Status.STALE
    assert dispatch(db, program, cap, Op.READ, body=read).body == b"abc\0test"
    assert dispatch(db, program, cap, Op.ROLLBACK, 2).version == 3
    assert dispatch(db, program, cap, Op.READ, body=read).body == b"abc" + bytes(5)
    assert dispatch(db, program, cap, Op.ROLLBACK, 3).status == Status.NO_HISTORY


def test_concurrent_frames_compare_and_swap(app):
    db, program, cap = app
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: dispatch(db, program, cap, Op.STEP, 1, bytes([4])), range(2)))
    assert sorted(r.status for r in results) == [Status.OK, Status.STALE]
    obs = dispatch(db, program, cap, Op.OBSERVE)
    assert obs.version == 2 and obs.body[4:6] == bytes([4, 0])


def test_kernel_rejects_speculative_edits(app):
    db, program, cap = app
    orig = wire.split_blocks(simple_program())[1]
    for handle, block, status in (
            (2, orig, Status.INVALID),
            (1, orig[:4] + wire.pack([wire.OPS["ud2"]]), Status.FAULT),
            (1, orig[:4] + wire.pack([999]), Status.INVALID)):
        packet = struct.pack("<H", handle) + block
        assert dispatch(db, program, cap, Op.PATCH_BLOCK, 1, packet).status == status
    candidate = struct.pack("<H", 1) + wire.split_blocks(simple_program(True))[1]
    validation = dispatch(db, program, cap, Op.VALIDATE_BLOCK, 1, candidate)
    assert validation.status == Status.OK and validation.version == 1
    assert dispatch(db, program, cap, Op.PATCH_BLOCK, 1, candidate).version == 2
    assert dispatch(db, program, cap, Op.STEP, 2, b"\0").body[5] == 1
    assert dispatch(db, program, cap, Op.STEP, 3, b"\0").status == Status.ENDED
    assert dispatch(db, program, cap, Op.ROLLBACK, 3).version == 4
    assert dispatch(db, program, cap, Op.STEP, 4, b"\0").body[5] == 0


def test_malformed_and_quota(tmp_path, monkeypatch):
    import kernel as module
    kernel = Kernel(tmp_path / "bad.db")
    for packet in (b"", bytes(7), bytes(MAX_PACKET + 1), creation(b"garbage"),
                   creation(simple_program())[:-1], creation(simple_program(), arena=0)):
        assert Reply.unpack(kernel.dispatch(packet)).status != Status.OK
    monkeypatch.setattr(module, "MAX_APPS", 1)
    assert Reply.unpack(kernel.dispatch(creation(simple_program()))).status == Status.OK
    assert Reply.unpack(kernel.dispatch(creation(simple_program()))).status == Status.LIMIT


def test_combined_rights_and_cross_program_tokens(app):
    db, program, cap = app
    other = Reply.unpack(Kernel(db).dispatch(creation(simple_program())))
    assert dispatch(db, other.program, cap, Op.STEP, 1, b"\0").status == Status.DENIED
    assert dispatch(db, program, other.body, Op.ROLLBACK, 1).status == Status.DENIED
    # Exact upper and lower boundaries for granted writes and typed reads.
    for region, offset, data in [(1, 7, b"xy"), (1, 8, b"x"), (2, 4, b"x"), (3, 4, b"x")]:
        r = dispatch(db, program, cap, Op.WRITE, 1, struct.pack("<HI", region, offset) + data)
        assert r.status == Status.DENIED
    assert dispatch(db, program, cap, Op.READ, body=struct.pack("<HII", 1, 63, 2)).status == Status.INVALID
    assert dispatch(db, program, cap, Op.READ, body=struct.pack("<HII", 1, 63, 1)).body == b"\0"
    assert dispatch(db, program, cap, Op.READ, body=struct.pack("<HII", 3, 0, 0)).status == Status.INVALID


def test_storage_abort_preserves_data_and_previous_undo(app):
    db, program, cap = app
    packet = struct.pack("<HI", 1, 4)
    assert dispatch(db, program, cap, Op.WRITE, 1, packet + b"one!").version == 2
    with sqlite3.connect(db) as inject:
        inject.execute("""CREATE TRIGGER stop_update BEFORE UPDATE ON apps
                       BEGIN SELECT RAISE(ABORT, 'storage failure'); END""")
    assert dispatch(db, program, cap, Op.WRITE, 2, packet + b"two!").status == Status.UNAVAILABLE
    read = struct.pack("<HII", 1, 4, 4)
    assert dispatch(db, program, cap, Op.READ, body=read).body == b"one!"
    with sqlite3.connect(db) as repair:
        repair.execute("DROP TRIGGER stop_update")
    assert dispatch(db, program, cap, Op.ROLLBACK, 2).version == 3
    assert dispatch(db, program, cap, Op.READ, body=read).body == bytes(4)
    assert dispatch(db, program, cap, Op.ROLLBACK, 2).status == Status.STALE


def test_fault_after_guest_store_discards_partial_state(tmp_path):
    import convert
    db = tmp_path / "fault.db"
    stream = convert.convert("mov rbp,0x10100000\nmov dword [rbp],123\nud2")
    result = Reply.unpack(Kernel(db).dispatch(creation(stream)))
    assert result.status == Status.OK
    assert dispatch(db, result.program, result.body, Op.STEP, 1, b"\0").status == Status.FAULT
    r = dispatch(db, result.program, result.body, Op.READ, body=struct.pack("<HII", 1, 0, 4))
    assert r.version == 1 and r.body == bytes(4)
