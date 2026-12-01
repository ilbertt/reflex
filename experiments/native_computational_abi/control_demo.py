"""Replay a live game edit through numeric control packets against a temporary kernel."""
import argparse
import json
from pathlib import Path
import resource
import statistics
import struct
import sys
import tempfile
import time

from frame import MAX_STATE, PIXEL_BYTES, STACK_SIZE, run_frame, run_worker
from kernel import Kernel, Op, Reply, Status, _encode, command, creation
import wire


def measure_overhead(stream, directory, repeats=5):
    """Time the same first frame in all three modes. Each trial creates a fresh store."""
    code = _encode(stream)
    state, pixels, stack = bytes(MAX_STATE), bytes(PIXEL_BYTES), bytes(STACK_SIZE)
    timings = {"in_process_us": [], "worker_us": [], "sqlite_and_worker_us": []}

    def timed(key, call):
        begin = time.perf_counter_ns()
        result = call()
        timings[key].append(round((time.perf_counter_ns() - begin) / 1000, 1))
        return result

    for i in range(repeats):
        path = directory / f"timing-{i}.sqlite"
        kernel = Kernel(path)
        ticket = Reply.unpack(kernel.dispatch(creation(stream)))
        assert ticket.status == Status.OK
        packet = command(Op.STEP, ticket.program, ticket.body, ticket.version, b"\0")
        # Alternate order to distribute cache warmup and thermal effects.
        calls = [
            ("in_process_us", lambda: run_frame(code, state, 0, 0, pixels, stack=stack)),
            ("worker_us", lambda: run_worker(code, state, 0, 0, pixels, stack)),
            ("sqlite_and_worker_us", lambda: Reply.unpack(kernel.dispatch(packet))),
        ]
        results = {name: timed(name, call) for name, call in calls[i % 3:] + calls[:i % 3]}
        direct, worker, persisted = (results[name] for name in timings)
        assert direct == worker and persisted.status == Status.OK
        assert persisted.body == _expected_observation(direct)
    factor = 1 if sys.platform == "darwin" else 1024
    return dict(first_frame=True, repeats=repeats, raw_timings=timings,
                median_us={k: statistics.median(v) for k, v in timings.items()},
                database_bytes_after_one_frame=path.stat().st_size,
                driver_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * factor,
                max_child_peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * factor)


def _expected_observation(frame):
    import hashlib
    from frame import REG_NAMES
    from kernel import OBS
    return OBS.pack(0, 0, frame.status, *(frame.regs[r] for r in REG_NAMES),
                    hashlib.sha256(frame.state).digest(), hashlib.sha256(frame.pixels).digest())


def demonstrate(stream):
    with tempfile.TemporaryDirectory() as work:
        db = Path(work) / "game.db"
        create = Reply.unpack(Kernel(db).dispatch(creation(stream, grant=(8, 4))))
        assert create.status == Status.OK
        cap, program, version = create.body, create.program, create.version
        events = []

        def send(op, data=b"", expect=Status.OK):
            nonlocal version
            start = time.perf_counter_ns()
            # Opening the store anew exercises durability across client sessions.
            response = Reply.unpack(Kernel(db).dispatch(command(op, program, cap, version, data)))
            elapsed = time.perf_counter_ns() - start
            assert response.status == expect, (op, response.status)
            if response.status == Status.OK:
                version = response.version
            events.append(dict(operation=op.name, status=expect.name, version=version,
                               latency_us=round(elapsed / 1000, 1)))
            return response.body

        def velocity():
            return struct.unpack("<i", send(Op.READ, struct.pack("<HII", 1, 8, 4)))[0]

        def step(keys=0):
            send(Op.STEP, bytes([keys]))
            return velocity()

        first = step()
        assert first == 23
        send(Op.WRITE, struct.pack("<HIi", 1, 8, 128))
        after_write = step()
        assert after_write == 151
        # The verified Flappy Bird program has a single gravity block. Identify
        # it by its typed operands, so branch relocation is left to the linker.
        original_op = [wire.OPS["add"], wire.MEM32, wire.BASE + 5, wire.NONE, wire.SCALE,
                       *wire.integer(8), wire.IMM, *wire.integer(23)]
        handles = [h for h, b in wire.split_blocks(stream).items()
                   if b[4:] == wire.pack(original_op)]
        assert len(handles) == 1
        handle, = handles
        original = send(Op.GET_BLOCK, struct.pack("<H", handle))
        replacement = original[:4] + wire.pack(original_op[:-1] + wire.integer(400))
        patch = struct.pack("<H", handle) + replacement
        send(Op.VALIDATE_BLOCK, patch)
        send(Op.PATCH_BLOCK, patch)
        assert velocity() == after_write
        after_patch = step()
        assert after_patch == 530
        changed_pixels = send(Op.OBSERVE)[-32:].hex()
        send(Op.ROLLBACK)
        assert velocity() == after_write
        # This is a well-formed replacement, rejected when validation executes
        # a frame that terminates abnormally. Its speculative state is discarded.
        invalid = struct.pack("<H", handle) + original[:4] + wire.pack([wire.OPS["ud2"]])
        before_rejection = version
        send(Op.PATCH_BLOCK, invalid, Status.FAULT)
        assert version == before_rejection and send(Op.GET_BLOCK, struct.pack("<H", handle)) == original
        after_rollback = step()
        assert after_rollback == 174
        restored_pixels = send(Op.OBSERVE)[-32:].hex()
        assert restored_pixels != changed_pixels
        flap = step(16)
        assert flap < 0
        return dict(application="upstream apps160/flappy_bird", backend="Unicorn frame worker",
                    state_region=1, velocity_offset=8, gravity_block=handle, arena_bytes=65536,
                    original_velocity=first, edited_velocity_on_next_frame=after_write,
                    patched_velocity_on_next_frame=after_patch, rolled_back_velocity_on_next_frame=after_rollback,
                    velocity_after_action=flap, patched_frame_sha256=changed_pixels,
                    rolled_back_frame_sha256=restored_pixels, events=events,
                    overhead=measure_overhead(stream, Path(work)))


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stream", nargs="?", type=Path, default=root / "artifacts/flappy_bird/program.rabi")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(demonstrate(args.stream.read_bytes()), indent=2) + "\n"
    if args.output:
        args.output.write_text(result)
    print(result, end="")
