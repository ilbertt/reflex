"""Numerical wire/encoder regression tests and independent upstream differentials."""
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import convert
import wire
from frame import run_frame
from reference import assemble


class CompilerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.stream = Path(self.temp.name) / "in.rabi"
        self.image = Path(self.temp.name) / "out.bin"
        self.encoder = os.environ.get("REFLEX_ENCODER", str(ROOT / "target/release/reflex-encode"))

    def invoke(self, stream, check=True):
        self.stream.write_bytes(stream)
        return subprocess.run([self.encoder, self.stream, self.image], capture_output=True, check=check)

    def test_numeric_only_construction(self):
        # mov eax, 42; present. No assembly parser in this construction path.
        ids = [64, 513, 1, 80, 114, 340, 37, 65]
        stream = wire.from_symbols(ids)
        self.assertEqual(ids, wire.symbols(stream))
        rows = wire.model_ids(stream)
        self.assertEqual(rows, [130560 + symbol for symbol in ids])
        with self.assertRaises(ValueError):
            wire.from_model_ids([1])  # original-language EOS is invalid here
        self.invoke(wire.from_model_ids(rows))
        self.assertEqual(self.image.read_bytes(), bytes.fromhex("b82a000000cd800f0b"))

    def test_canonical_migration(self):
        source = "mov rbp,0x10100000\nfoo: add eax,1\njnz foo\njmp exit"
        renamed = "mov rbp,269484032\nbar: add eax,0x1\njne bar\njmp exit"
        a, b = map(convert.convert, (source, renamed))
        self.assertEqual(a, b)
        self.assertIn(wire.REGION + 1, wire.symbols(a))
        blocks = wire.split_blocks(a)
        self.assertEqual(list(blocks), [1, 2, 3])
        self.assertEqual(a, wire.replace_block(a, 2, blocks[2]))
        with self.assertRaises(ValueError):
            wire.replace_block(a, 3, blocks[2])
        with self.assertRaises(ValueError):
            wire.replace_block(a, 2, blocks[2] + blocks[1])

    def test_rejection_does_not_publish(self):
        self.invoke(convert.convert("ret"))
        original = self.image.read_bytes()
        cases = [
            (0,), (65,), (64, 514, 22, 65), (64, 513, 22, 65, 38),
            (64, 513, 22, 64, 513, 22, 65), (64, 513, 23, 515, 65),
            (64, 513, 23, 0xffff, 65), (64, 513, 1, 80, 114, 384, 256, 65),
            (64, 513, 1, 80, 114, *([511]*11), 65),
            (64, 513, 1, 80, 112, 128, 148, 161, 256, 65),
            (64, 513, 2, 80, 96, 65), (64, 513, 1, 80, 804, 65),
            (64, 513, 1, 112, 128, 160, 162, 256, 80, 65),
            (64, 513, 1, 80, 81, 82, 83, 65),
        ]
        for words in cases:
            with self.subTest(words=words):
                self.assertNotEqual(self.invoke(wire.MAGIC + wire.pack(words), False).returncode, 0)
                self.assertEqual(self.image.read_bytes(), original)
        for data in (b"", b"RABI\x01\x00", wire.MAGIC + b"\x00", wire.MAGIC + bytes(131074)):
            self.assertNotEqual(self.invoke(data, False).returncode, 0)
        # Exceeds code budget without exceeding input cap.
        too_long = wire.from_symbols([64, 513] + [41] * 32768 + [65])
        self.assertNotEqual(self.invoke(too_long, False).returncode, 0)

    def test_all_reference_apps(self):
        apps = sorted((ROOT / "reference/apps160").glob("*.uasm"))
        self.assertEqual(len(apps), 5)
        for app in apps:
            with self.subTest(app=app.stem):
                source = app.read_text()
                self.invoke(convert.convert(source))
                self.assertEqual(self.image.read_bytes(), assemble(source) + b"\x0f\x0b")

    def test_operand_encoding(self):
        # Include every instruction family, both REX extensions, disp8 boundaries,
        # addressing through r12/r13, a negative displacement and a forward call.
        source = """
mov rbp,0x10100000
mov r11,4294967296
mov r10d,4294967295
mov r9,r11
mov r10,[rbp+128]
mov [rbp+r10*8-128],r9
mov qword [r12+127],-128
add r9,r10
or r9,128
and r9,127
xor r9,r9
sub dword [r13-129],127
cmp r8d,[r12+r11*2]
test r8d,r10d
test qword [r13],1
lea r10,[rbp+r12*4+128]
imul eax,edi,-45
imul r9,r8
imul r10d,19
not r9
neg dword [rbp]
inc r8
dec r10d
div r8
idiv ecx
shl r8,1
shr r9,cl
sar eax,31
push r12
pop r9
call later
jmp exit
later:
cdq
cqo
pause
nop
movzx r9d,byte [rbp]
movsxd r12,edx
ret
"""
        self.invoke(convert.convert(source))
        self.assertEqual(self.image.read_bytes(), assemble(source) + b"\x0f\x0b")

    def test_randomized_memory_and_register_traces(self):
        rng = random.Random(3701)
        registers = "eax ebx ecx edx esi edi r8d r9d r10d r11d".split()
        for case in range(12):
            with self.subTest(case=case):
                lines = ["mov rbp,0x10100000"]
                for r in registers:
                    lines.append(f"mov {r},{rng.randrange(2**32)}")
                for _ in range(24):
                    a, b = rng.sample(registers, 2)
                    offset = rng.choice([0, 4, 8, 124, 128, 132, 256])
                    operand = f"[rbp+{offset}]"
                    n = rng.choice([-129, -128, -1, 0, 1, 127, 128, 100000])
                    lines.append(rng.choice([f"mov {operand},{a}", f"mov {a},{operand}",
                        f"xor {a},{b}", f"add {a},{n}", f"sub {a},{b}", f"or {a},{n}",
                        f"and {a},{n}", f"sar {a},3", f"imul {a},{b},{n}", f"neg {a}"]))
                lines += ["mov [r15],ecx", "xor eax,eax", "jmp exit"]
                source = "\n".join(lines)
                self.invoke(convert.convert(source))
                actual = self.image.read_bytes()
                expected = assemble(source)
                self.assertEqual(actual, expected + b"\x0f\x0b")
                state = rng.randbytes(4096)
                a, b = (run_frame(program, state, case, case) for program in (actual, expected))
                self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
