"""Semantic comparison of independent frontends using the identical x86 guest."""

import os
import random
import struct
import subprocess
from pathlib import Path

import pytest

from convert import convert
from frame import FrameFault, run_frame
from reference import HERE as REFERENCE, assemble

ROOT = Path(__file__).resolve().parents[1]
ENCODER = Path(os.environ.get("REFLEX_ENCODER", ROOT / "target/release/reflex-encode"))
ARENA = bytes(65536)


def compile_pair(source, directory):
    a = assemble(source)
    abi = directory / "program.rabi"
    abi.write_bytes(convert(source))
    code = directory / "program.bin"
    # This process receives only numerical commands. The .uasm isn't on disk here.
    subprocess.run([ENCODER, abi, code], check=True, capture_output=True, cwd=directory)
    return a, code.read_bytes()


def compare(a, b):
    assert a.status == b.status
    assert a.state == b.state
    assert a.pixels == b.pixels
    # INT stops after the instruction. Its relocated address and stale internal
    # call return addresses in dead stack slots can differ between encoders.
    for reg in a.regs.keys() - {"rip"}:
        assert a.regs[reg] == b.regs[reg], reg


@pytest.mark.parametrize(("body", "expected"), [
    ("mov r9d,7\nadd r9d,13", 20),
    ("mov r9d,7\nsub r9d,9", 0xFFFFFFFE),
    ("mov r9d,0xF0\nor r9d,0x0F\nand r9d,7\nxor r9d,3", 4),
    ("mov r9d,1\nshl r9d,31\nsar r9d,3", 0xF0000000),
    ("mov r9d,126\nmov ecx,2\nshr r9d,cl", 31),
    ("mov r9d,15\nmov ebx,-3\nimul r9d,ebx", 0xFFFFFFD3),
    ("mov ecx,5\nimul r9d,ecx,17", 85),
    ("mov r9d,7\nneg r9d\nnot r9d\ninc r9d\ndec r9d", 6),
    ("mov eax,17\nmov ebx,5\nxor edx,edx\ndiv ebx\nmov r9d,edx", 2),
    ("mov eax,-17\ncdq\nmov ecx,5\nidiv ecx\nmov r9d,eax", 0xFFFFFFFD),
    ("mov r9d,2\npush r9\nmov r9d,0\npop r9", 2),
    ("mov r9d,0\nmov ecx,3\nloop1:\ninc r9d\ndec ecx\njnz loop1", 3),
    ("mov r9d,4\ncall bump\njmp done\nbump:\nadd r9d,3\nret\ndone:", 7),
    ("mov ecx,3\nlea rsi,[rbp+rcx*4+32]\nmov dword [rsi],53\nmov r9d,[rbp+44]", 53),
])
def test_instruction_effects(tmp_path, body, expected):
    source = "mov rbp,0x10100000\n" + body + "\nmov [rbp],r9d\nmov eax,0\nret\n"
    a, b = [run_frame(code, ARENA, tick=0, keys=0) for code in compile_pair(source, tmp_path)]
    compare(a, b)
    assert a.regs["r9"] == expected
    assert struct.unpack_from("<I", a.state)[0] == expected


@pytest.mark.parametrize("seed", range(32))
def test_random_word_program(tmp_path, seed):
    rng = random.Random(seed)
    reg = rng.choice(["ebx", "esi", "r9d", "r10d", "r11d"])
    expected = rng.randrange(2**32)
    source = ["mov rbp,0x10100000", f"mov {reg},{expected}"]
    for offset in range(0, 64, 4):
        op = rng.choice(("add", "sub", "xor", "or", "and", "shl", "shr"))
        operand = rng.randrange(1, 31) if op in ("shl", "shr") else rng.randrange(2**32)
        expected = {"add": int.__add__, "sub": int.__sub__, "xor": int.__xor__,
                    "or": int.__or__, "and": int.__and__, "shl": int.__lshift__,
                    "shr": int.__rshift__}[op](expected, operand) & 0xFFFFFFFF
        source.extend((f"{op} {reg},{operand}", f"mov [rbp+{offset}],{reg}"))
    source += ["mov eax,0", "ret"]
    a, b = [run_frame(code, ARENA, 0, 0) for code in compile_pair("\n".join(source), tmp_path)]
    compare(a, b)
    assert struct.unpack_from("<I", a.state, 60)[0] == expected


@pytest.mark.parametrize("file", sorted((REFERENCE / "apps160").glob("*.uasm")), ids=lambda p: p.stem)
def test_complete_programs(tmp_path, file):
    code_pair = compile_pair(file.read_text(), tmp_path)
    endings = []
    for tape in ((0,) * 8, (0, 2, 2, 4, 16, 8, 1, 0)):
        states = [None, None]
        for n, keys in enumerate(tape):
            for i, code in enumerate(code_pair):
                last = states[i]
                states[i] = run_frame(code, last.state if last else ARENA, n*1000//60,
                                      keys, last.pixels if last else None,
                                      stack=last.stack if last else None)
            compare(*states)
            assert states[0].status == 0
        endings.append(states[0])
    idle, active = endings
    assert len(set(struct.iter_unpack("<I", active.pixels))) >= 2
    assert idle.pixels != active.pixels
    assert idle.state != active.state


def test_reference_diagnostic():
    with pytest.raises(ValueError, match="line 2: unknown mnemonic"):
        assemble("mov eax,0\ninvalid_word eax,1\n")


def test_guest_fault_equivalence(tmp_path):
    for code in compile_pair("ud2", tmp_path):
        with pytest.raises(FrameFault):
            run_frame(code, ARENA, 0, 0)
