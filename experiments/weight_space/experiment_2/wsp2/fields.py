"""Structured RV32I fields; no whole-word codebook."""
from __future__ import annotations

from dataclasses import dataclass

from reflex.riscv import add, addi, sub
from .machine import NR

FIELD_OPS = ("addi", "add", "sub", "ecall")


@dataclass(frozen=True)
class Fields:
    op: str
    rd: int = 0
    rs1: int = 0
    rs2: int = 0
    imm: int = 0


def encode(f: Fields):
    if f.op == "addi": return addi(f.rd, f.rs1, f.imm)
    if f.op == "add": return add(f.rd, f.rs1, f.rs2)
    if f.op == "sub": return sub(f.rd, f.rs1, f.rs2)
    if f.op == "ecall": return 0x73
    raise ValueError(f)


def copy_fd(): return Fields("addi", 10, 20)
def copy_buf(): return Fields("addi", 11, 21)
def copy_len(): return Fields("addi", 12, 22)
def set_nr(op): return Fields("addi", 17, 0, imm=NR[op])
def ecall(): return Fields("ecall")
def advance(): return Fields("add", 21, 21, 10)
def reduce_len(): return Fields("sub", 22, 22, 10)
def noop(): return Fields("addi", 0, 0)
def exit_set(): return Fields("addi", 17, 0, imm=93)
def exit_code(code): return Fields("addi", 10, 0, imm=code)


def reference_fields(s):
    """Static protocol compiler used for labels and deterministic control only."""
    out = []
    cursor = 0
    terminal = False
    for op_index, op in enumerate(s.ops):
        out += [copy_fd()]
        if op in ("read", "write"): out += [copy_buf(), copy_len()]
        out += [set_nr(op), ecall()]
        outcome = s.outcomes[cursor]; cursor += 1
        if outcome == "eintr" and op in ("read", "write"):
            out += [copy_fd(), set_nr(op), ecall()]
            outcome = s.outcomes[cursor]; cursor += 1
        elif outcome == "partial" and op == "write":
            out += [advance(), reduce_len(), copy_fd(), copy_buf(), copy_len(), ecall()]
            outcome = s.outcomes[cursor]; cursor += 1
        if outcome in ("error", "eintr") or s.fd == 99:
            terminal = True
            break
        # A short read is complete; a successful close returns zero.
        if op_index == 0: out += [noop()]
    out += [exit_set(), exit_code(1 if terminal else 0), ecall()]
    return out
