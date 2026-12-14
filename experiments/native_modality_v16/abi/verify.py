"""Host-only R16 differential and rejection checks. Python 3.11+, CC."""
import argparse
from collections import Counter
import ctypes as C
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
I = C.c_int32
P = C.POINTER(I)
MASK = -(1 << 31)
MAX = (1 << 31) - 1
SENTINEL = 0x13572468


class Program(C.Structure):
    _fields_ = [("n", I), ("rows", (I * 4) * 96)]


def encode(rows):
    assert 0 < len(rows) <= 96
    assert all(1 <= len(r) <= 4 for r in rows)
    # Independent byte packing, then C struct decoding.
    data = struct.pack("<i", len(rows)) + b"".join(
        struct.pack("<4i", *row, *([0] * (4-len(row)))) for row in rows)
    data = data.ljust(1540, b"\0")
    prog = Program.from_buffer_copy(data)
    assert bytes(prog) == data
    assert [list(prog.rows[i][:len(row)]) for i, row in enumerate(rows)] == [list(r) for r in rows]
    return prog


def build(path, sanitize):
    flags = ["-fsanitize=undefined", "-fno-sanitize-recover=all"] if sanitize else []
    subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-O2", "-Wall", "-Wextra",
                    "-Werror", "-fPIC", "-shared", *flags, ROOT/"vm.c", ROOT/"native.c",
                    "-o", path], check=True)
    lib = C.CDLL(str(path))
    lib.r16_run.argtypes = [C.POINTER(Program), P, I, P, I, P, P]
    lib.r16_run.restype = I
    lib.r16_validate.argtypes = [C.POINTER(Program)]
    lib.r16_validate.restype = I
    lib.native_order.argtypes = [P, I]
    lib.native_order.restype = None
    lib.native_total.argtypes = [P, I, I]
    lib.native_total.restype = C.c_int64
    lib.native_find.argtypes = [P, I, I]
    lib.native_find.restype = I
    return lib


# Insertion sort. The inner loop moves a prefix right until the key fits.
SORT = [(2,1,0), (5,2,1), (11,3,2), (9,4,3,1), (15,4,18),
        (18,5,0,3), (11,6,3), (15,6,15), (7,7,6,2), (18,8,0,7),
        (9,9,5,8), (15,9,15), (19,0,6,8), (11,6,7), (14,7),
        (19,0,6,5), (6,3,3,2), (14,3), (13,1)]

# State specifies needle or exclusive threshold.
FIND = [(2,1,0), (3,2), (5,3,1), (9,5,4,1), (15,5,11), (18,6,0,4),
        (10,7,6,2), (15,7,9), (13,4), (6,4,4,3), (14,3), (5,4,-1), (13,4)]
TOTAL = [(2,1,0), (3,2), (5,3,1), (9,5,4,1), (15,5,11), (18,6,0,4),
         (9,7,2,6), (15,7,9), (6,8,8,6), (6,4,4,3), (14,3), (13,8)]

# Reverse through a runtime-length byte buffer. Embedded zero is data.
REVERSE = [(2,1,0), (16,2,1,2), (5,3,1), (9,4,5,1), (15,4,9), (18,6,0,5),
           (19,2,5,6), (6,5,5,3), (14,3), (2,7,2), (15,5,16),
           (7,5,5,3), (18,6,2,5), (19,0,8,6), (6,8,8,3), (14,10),
           (17,2), (13,7)]

# Caller sends the input reference to a routine which calls a scalar
# squaring routine once per item, updating a persistent sum across calls.
COMPOUND = [(12,1,2,0), (13,1), (2,1,0), (3,2), (5,3,1), (9,4,5,1),
            (15,4,12), (18,6,0,5), (12,7,15,6), (6,2,2,7), (6,5,5,3),
            (14,5), (4,2), (13,2), (14,0), (8,1,0,0), (13,1)]

FACTORIAL = [(3,1), (12,2,3,1), (13,2), (5,1,1), (15,0,9), (7,2,0,1),
             (12,3,3,2), (8,4,0,3), (13,4), (13,1)]


def verify(lib, seed, rounds):
    rng = random.Random(seed)
    counts, statuses = Counter(), Counter()
    ticks = 0

    def trial(group, program, values=(), state=0, *, want=None, rc=0, after=None,
              saved=None, fuel=1000000, steps=None):
        nonlocal ticks
        prog = program if isinstance(program, Program) else encode(program)
        assert lib.r16_validate(C.byref(prog)) == (1 if rc == 1 and steps == 0 and
                                                  0 < fuel <= 1000000 else 0)
        data = (I * 66)(SENTINEL, *values, *([SENTINEL]*(65-len(values))))
        base = C.cast(C.byref(data, 4), P)
        pending, out, used = I(state), I(SENTINEL), I(-1)
        got = lib.r16_run(C.byref(prog), base, len(values), C.byref(pending),
                          fuel, C.byref(out), C.byref(used))
        assert got == rc, (group, got, rc, values, state, used.value)
        assert 0 <= used.value <= max(0, fuel)
        assert steps is None or used.value == steps, (group, steps, used.value)
        assert pending.value == (state if rc or saved is None else saved), group
        assert out.value == (SENTINEL if rc else want), (group, out.value, want)
        expected = values if rc or after is None else after
        assert list(data) == [SENTINEL, *expected, *([SENTINEL]*(65-len(values)))], group
        counts[group] += 1
        statuses[rc] += 1
        ticks += used.value
        return pending.value

    # Static rejection includes unreachable malformed rows.
    for bad in [(0,), (22,), (MAX,), (MASK,), (5,16,1), (6,0,1,16), (11,-1,2),
                (15,2,-1), (14,2), (13,1,1), (12,0,2,1), (16,3,2,9), (1,1,2)]:
        trial("shape", [(13,1), bad], rc=1, steps=0)
    for n in (MASK,-1,0,97,MAX):
        trial("shape", Program(n), rc=1, steps=0)
    for bad in (-1,0,1000001,MAX):
        trial("fuel_range", [(13,1)], rc=1, steps=0, fuel=bad)
    trial("largest_program", [(14,95)]+[(5,1,3)]*94+[(13,1)], want=0, steps=2)
    trial("fallthrough", [(3,1)], rc=1, steps=1)
    for fuel in (1,2,17,1000000):
        trial("fuel_loop", [(14,0)], rc=5, steps=fuel, fuel=fuel)
    trial("depth", [(12,1,0,1)], rc=7, steps=16)
    trial("budget_exact", [(5,1,1),(13,1)], want=1, steps=2, fuel=2)
    for code, seq in [
        (2,[(16,1,2,1),(11,3,1),(17,1),(16,1,2,1),(2,2,3)]),
        (2,[(16,1,2,2),(17,1),(17,1)]),
        (2,[(16,1,2,1),(12,2,4,1),(2,2,1),(13,2),(17,0),(13,1)]),
        (3,[(17,0)]), (3,[(18,2,1,1)]), (3,[(6,1,0,1)]), (3,[(2,1,1)]),
        (3,[(13,0)]), (3,[(4,0)]), (3,[(15,0,0)]), (3,[(19,0,1,0)]),
        (3,[(18,3,0,0)]), (3,[(16,1,0,1)]),
        (4,[(5,2,-1),(18,1,0,2)]), (4,[(5,2,1),(19,0,2,3)]),
        (4,[(5,2,65),(16,1,2,1)]), (4,[(5,2,-1),(16,1,2,2)]),
        (8,[(16,1,2,1)]*9), (9,[(20,1,1,1)]), (9,[(21,1,1,1)])]:
        trial("typed_fault", seq, [1], rc=code)
    for byte in (-1,256,MAX,MASK):
        trial("byte_range", REVERSE, [0,255,byte], rc=4)
    for length in (0,1,64):
        trial("allocate", [(5,1,length),(16,1,1,1),(2,2,1),(17,1),(13,2)], want=length)
    trial("zeroed_reallocation", [(5,1,1),(16,2,1,1),(19,2,3,1),(17,2),
                                  (16,2,1,1),(18,4,2,3),(13,4)], want=0)
    for op in (6,7,8,9,10,20,21):
        for x in (MASK,MAX,-1,0,1,7,-9):
            for y in (MASK,MAX,-1,0,1,2,-5):
                seq=[(5,1,x),(5,2,y),(op,1,1,2),(13,1)]
                if op in (20,21) and not y:
                    trial("arithmetic",seq,rc=9)
                    continue
                q=(abs(x)//abs(y)) * (-1 if (x<0)!=(y<0) else 1) if y else 0
                expected={6:x+y,7:x-y,8:x*y,9:int(x<y),10:int(x==y),20:q,21:x-q*y}[op]
                trial("arithmetic",seq,want=expected,rc=0 if MASK<=expected<=MAX else 6)
    for n in range(13):
        import math
        trial("recursive",FACTORIAL,state=n,want=math.factorial(n))
    trial("recursive",FACTORIAL,state=13,rc=6)
    trial("recursive",FACTORIAL,state=15,rc=7)
    # Start by staging actual writes to both state and input. Every failure
    # below must preserve the caller buffers, including the output sentinel.
    prefix=[(5,1,MAX),(4,1),(19,0,2,1)]
    for suffix,rc in [([(14,3)],5), ([(6,2,1,1)],6), ([(18,3,0,1)],4),
                      ([(13,0)],3), ([(12,1,3,1)],7), ([(21,1,1,2)],9)]:
        trial("atomic_fault",prefix+suffix,[17],state=3,rc=rc,fuel=50)
    # Copy a caller's reference into a new frame and return an integer.
    trial("call_reference", [(12,1,2,0),(13,1),(1,3),(5,1,7),(19,3,2,1),(13,1)],
          [5],want=7,after=[7])
    trial("string",REVERSE,list(b"Reflex\x00\xff"),want=8,after=list(b"\xff\x00xelfeR"))
    for i in range(rounds):
        n = i%65
        xs=[rng.randrange(-999,1000) for _ in range(n)]
        arr=(I*64)(*xs)
        needle=rng.choice(xs) if xs and i%2 else rng.randrange(-999,1000)
        index=xs.index(needle) if needle in xs else -1
        assert index==lib.native_find(arr,n,needle)
        trial("search",FIND,xs,needle,want=index)
        total=sum(v for v in xs if v>needle)
        assert total==lib.native_total(arr,n,needle)
        trial("filtered_sum",TOTAL,xs,needle,want=total)
        lib.native_order(arr,n)
        assert sorted(xs)==list(arr[:n])
        trial("nested_sort",SORT,xs,want=n,after=sorted(xs))
        bs=[rng.randrange(256) for _ in range(n)]
        trial("byte_reverse",REVERSE,bs,want=n,after=list(reversed(bs)))
        state=rng.randrange(-1000,1000)
        for group in (xs,xs[::-1]):
            expected=state+sum(x*x for x in group)
            state=trial("nested_state",COMPOUND,group,state,want=expected,saved=expected)
        # Randomize the failure after an actual write and independent state.
        if n:
            trial("atomic_budget",prefix+[(14,3)],xs,state,rc=5,fuel=rng.randint(4,200))
        # Fuzz all signed words while requiring an invalid register at load.
        bad=rng.choice([rng.randint(MASK,-1),rng.randint(16,MAX)])
        trial("bad_register",[(18,1,bad,rng.randrange(16)),(13,1)],rc=1,steps=0)
    return dict(seed=seed, rounds=rounds, cases=sum(counts.values()), tests=dict(counts),
                statuses=dict(statuses), charged_rows=ticks)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("--rounds",type=int,default=325)
    parser.add_argument("--seed",type=int,default=160073)
    parser.add_argument("--sanitize",action="store_true")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        result=verify(build(Path(work)/"r16.so",args.sanitize),args.seed,args.rounds)
    report=json.dumps(result,indent=2,sort_keys=True)+"\n"
    if args.out:
        args.out.write_text(report)
    print(report,end="")
