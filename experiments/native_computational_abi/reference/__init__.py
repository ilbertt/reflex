"""Pinned Zero-App OS micro-assembler running in an isolated Unicorn guest."""

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import unicorn as uc
from unicorn import x86_const as x86

HERE = Path(__file__).resolve().parent
REVISION = "31ec3af03ce17c3179488357e24adcf0b3db738e"
IMAGE = (HERE / "uasm.bin").read_bytes()
if hashlib.sha256(IMAGE).hexdigest() != "2f0feb957d05be6d6e234f41a76c4b321e2b06ae70b703a6daa6a61f6d7bf8bd":
    raise RuntimeError("pinned reference assembler image digest mismatch")
ENTRY, ERROR_LINE, ERROR_TEXT, INSNS, BSS_END = struct.unpack_from("<5Q", IMAGE, 8)
CODE, BSS, SOURCE, OUTPUT, STACK, RETURN = (n << 20 for n in range(1, 7))
LIMIT = 65536


@dataclass(frozen=True)
class Assembly:
    code: bytes
    instructions: int
    guest_setup_ns: int
    parse_encode_relocate_ns: int


def _pages(length):
    return max(4096, (length + 4095) & ~4095)


def assemble_measured(source: str) -> Assembly:
    """Run the actual routine, including upstream parsing and label resolution."""
    data = source.encode("ascii")
    if len(data) > LIMIT:
        raise ValueError("assembly input exceeds 64 KiB")
    start = perf_counter_ns()
    cpu = uc.Uc(uc.UC_ARCH_X86, uc.UC_MODE_64)
    rw = uc.UC_PROT_READ | uc.UC_PROT_WRITE
    cpu.mem_map(CODE, _pages(len(IMAGE)), uc.UC_PROT_READ | uc.UC_PROT_EXEC)
    cpu.mem_write(CODE, IMAGE)
    cpu.mem_map(BSS, _pages(BSS_END - BSS), rw)
    cpu.mem_map(SOURCE, _pages(len(data) + 1), uc.UC_PROT_READ)
    cpu.mem_write(SOURCE, data)
    cpu.mem_map(OUTPUT, LIMIT, rw)
    cpu.mem_map(STACK, LIMIT, rw)
    sp = STACK + LIMIT - 8
    cpu.mem_write(sp, struct.pack("<Q", RETURN))
    for reg, value in ((x86.UC_X86_REG_RSP, sp), (x86.UC_X86_REG_RDI, SOURCE),
                       (x86.UC_X86_REG_RSI, len(data)), (x86.UC_X86_REG_RDX, OUTPUT),
                       (x86.UC_X86_REG_RCX, LIMIT)):
        cpu.reg_write(reg, value)
    ready = perf_counter_ns()
    cpu.emu_start(ENTRY, RETURN, timeout=5_000_000, count=60_000_000)
    finished = perf_counter_ns()
    if cpu.reg_read(x86.UC_X86_REG_RIP) != RETURN:
        raise ValueError("reference assembler exceeded its execution limit")
    length = cpu.reg_read(x86.UC_X86_REG_RAX)
    if length > LIMIT:
        line, = struct.unpack("<I", cpu.mem_read(ERROR_LINE, 4))
        where, = struct.unpack("<Q", cpu.mem_read(ERROR_TEXT, 8))
        reason = "assembly failed"
        if CODE <= where < CODE + len(IMAGE):
            reason = IMAGE[where-CODE:].split(b"\0", 1)[0].decode("ascii")
        raise ValueError(f"line {line}: {reason}")
    count, = struct.unpack("<I", cpu.mem_read(INSNS, 4))
    return Assembly(bytes(cpu.mem_read(OUTPUT, length)), count, ready-start, finished-ready)


def assemble(source: str) -> bytes:
    return assemble_measured(source).code
