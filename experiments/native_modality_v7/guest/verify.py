"""Build the guest, exercise the native ABI and independently check each observation."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

from experiments.native_modality_v6.schedule_abi import A, Op, PolicyDevice
from . import Guest, build, DECIDE, ARM, FRAME
from .lifecycle_verify import verify_lifecycle

CATALOG = tuple((100+i, i, p) for i, p in enumerate((1, 0, 2, 2, 0, 3, 2), 1))


def comprehensive(rev, events):
    nodes = [(Op.FIELD, 1), (Op.FIELD, 2), (Op.CONST, 13), (Op.EQ, 1, 2),
             (Op.LT, 1, 2), (Op.LE, 1, 2), (Op.AND, 5, 6), (Op.OR, 4, 7),
             (Op.NOT, 8), (Op.ADD, 1, 2), (Op.SELECT, 9, 3, 10)]
    return [(A.BEGIN, rev), *((A.ADD, *node) for node in nodes),
            (A.SAVE, 8, 11, 9), *((A.BIND, e) for e in events), (A.COMMIT,)]


def verify(image):
    ref = PolicyDevice(CATALOG)
    packets, decisions, events, failures = [], [], [], []
    start = time.perf_counter_ns()
    with Guest(image) as guest:
        boot_ms = (time.perf_counter_ns() - start) / 1e6

        def step(p):
            expected = ref.step(p)
            actual = guest.step(p)
            assert actual == expected, (p, actual, expected)
            packets.append(dict(packet=p, observed=actual))
            if actual[0]:
                failures.append(p)
            return actual

        def decide(fields):
            actual = guest.decide(fields)
            assert actual == ref.decide(fields), (fields, actual, ref.decide(fields))
            decisions.append(dict(fields=fields, observed=actual))
            return actual

        def submit(p):
            for packet in p:
                assert step(packet)[0] == 0

        assert step((A.DISCOVER,))[2:-1] == tuple(t for r in CATALOG for t in r)
        for packet in [(A.COMMIT,), (A.BEGIN, 7), (A.BEGIN, 0), (A.ADD, Op.FIELD, 10),
                       (A.COMMIT,), (A.ABORT,), (A.BEGIN, 0), (A.ADD, Op.CONST, 1),
                       (A.ADD, Op.AND, 1, 1), (A.ABORT,),
                       (A.BEGIN, 0), (A.ADD, Op.ADD, 33, 1),
                       (A.ABORT,), (A.BEGIN, 0), (A.ADD, Op.CONST, 65536), (A.ABORT,)]:
            step(packet)
        submit(comprehensive(0, [101,102,105,107]))
        fixture_fields = (-5, 7, 0, 0, 0, 0, 0, 0, 2)
        assert decide(fixture_fields) == (True, 2, False)
        assert guest.probe() == (7, 5, 21)
        assert decide(fixture_fields) == (True, 2, False)
        check = guest.inspect()
        assert (check["code_flags"], check["data_flags"], check["text_flags"],
                check["private_flags"], check["last_ring"]) == (5, 15, 1, 11, 3)
        assert all(check[k] == 1 for k in ("paging", "write_protect", "pae", "nx"))
        assert check["writable_executable_pages"] == 0

        rng = random.Random(1907)
        values = [-(1<<31), -65535, -1, 0, 1, 65535, (1<<31)-1]
        cases = [(a,b) for a in values for b in values]
        cases.extend((rng.randint(-(1<<31), (1<<31)-1), rng.randint(-(1<<31), (1<<31)-1))
                     for _ in range(63))
        for i,(a,b) in enumerate(cases):
            decide((a, b, 0, 0, 0, 0, 0, 0, i%7+1))
        assert decide((-(1<<31), -1, 0, 0, 0, 0, 0, 0, 2))[1] == -(1<<31)
        assert decide(((1<<31)-1, (1<<31)-1, 0, 0, 0, 0, 0, 0, 2))[1] == (1<<31)-1

        # A poisoned or over-quota edit preserves the active program.
        submit([(A.BEGIN,1), *[(A.ADD,Op.CONST,1)]*32])
        assert step((A.ADD,Op.CONST,1)) == (5,)
        assert step((A.COMMIT,)) != (0,)
        assert decide(fixture_fields) == (True,2,False)
        submit([(A.ABORT,)])
        assert guest.command(ARM, (0,*fixture_fields)) == (1,)
        assert guest.command(DECIDE, (1,)) == (1,)
        assert guest.command(12345) == (1,)
        guest.process.stdin.write(FRAME.pack(0, 99, -55, 30, *([0]*28)))
        assert guest._read() == (99, -55, (1,))

        handle = guest.arm(1000, fixture_fields)
        assert guest.cancel(handle-1) == (2,)
        assert guest.command(ARM, (20,*fixture_fields)) == (2,)
        assert guest.cancel(handle) == (0,)
        assert guest.cancel(handle) == (2,)
        # No controller request or model invocation is made after arming. IRQ0 wakes HLT.
        before = time.perf_counter_ns()
        h = guest.arm(75, fixture_fields)
        observed_handle, event = guest.wait_event()
        elapsed_ms = (time.perf_counter_ns()-before)/1e6
        assert h == observed_handle and event[:6] == (1,75,1,1,2,0), event
        events.append(dict(handle=h,fields=fixture_fields,observed=event,host_elapsed_ms=elapsed_ms))
        # Arm under revision 1, commit a different rank before expiry, then go idle.
        h = guest.arm(1000, fixture_fields)
        submit([(A.BEGIN,1),(A.ADD,Op.CONST,91),(A.ADD,Op.EQ,1,1),
                (A.SAVE,2,1,2),(A.BIND,102),(A.COMMIT,)])
        observed_handle,event=guest.wait_event()
        assert observed_handle == h and event[:6] == (2,1000,2,1,91,1), event
        events.append(dict(handle=h,fields=fixture_fields,observed=event))
        final=guest.inspect()
        assert final["uart_overruns"] == final["writable_executable_pages"] == 0
        assert final["timer_events"] == 2 and final["idle_halts"]>check["idle_halts"]
    return dict(image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                image_bytes=image.stat().st_size, boot_handshake_host_ms=boot_ms,
                boot_mode="QEMU x86 TCG, 32-bit protected mode PAE + NX",
                guest_ram_bytes=16*1024*1024, frame_bytes=FRAME.size,
                rejected_steps=len(failures), step_observations=packets,
                decision_observations=decisions, event_observations=events,
                initial_live=check, final_live=final, page_fault_error_codes=[7,5,21])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--image", type=Path, help="Verify an existing image instead of building")
    args=parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.image:
        image=args.image
    else:
        image=build(args.out_dir)
        second=build(args.out_dir/"repeat")
        assert image.read_bytes()==second.read_bytes()
    result=verify(image)
    result["lifecycle_fixture"]=verify_lifecycle(image)
    result["same_toolchain_rebuild_checked"]=args.image is None
    if args.output:
        args.output.parent.mkdir(exist_ok=True,parents=True)
        args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if not k.endswith("observations") and k!="lifecycle_fixture"},indent=2))
    print("Matched",len(result["step_observations"]),"ABI responses and",
          len(result["decision_observations"]),"decision vectors; 2 autonomous timer deliveries.")


if __name__=="__main__":
    main()
