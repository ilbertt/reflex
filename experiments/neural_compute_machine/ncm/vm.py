"""Deterministic, bounded 32-bit virtual-register machine.

The VM executes actions directly; it does not contain or consult a reference
program during neural control. Memory is a sandboxed 64-word region at 0x5000.
All arithmetic wraps to uint32. LT is signed, SHR is logical, and shifts use the
low five bits of the shift-count register, matching RV32I.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

N_REGS = 16
MEM_WORDS = 64
MEM_BASE = 0x5000
MAX_PC = 256
UINT32 = 0xFFFFFFFF

OPS = (
    "CONST", "ADD", "SUB", "AND", "OR", "XOR", "SHL", "SHR",
    "EQ", "LT", "LOAD", "STORE", "BRANCH", "HALT",
)
OP_INDEX = {op: i for i, op in enumerate(OPS)}
BINARY_OPS = {"ADD", "SUB", "AND", "OR", "XOR", "SHL", "SHR", "EQ", "LT"}


def u32(value: int) -> int:
    return int(value) & UINT32


def s32(value: int) -> int:
    value = u32(value)
    return value - (1 << 32) if value & 0x80000000 else value


def signed(value: int, bits: int) -> int:
    mask = (1 << bits) - 1
    value = int(value) & mask
    return value - (1 << bits) if value & (1 << (bits - 1)) else value


@dataclass(frozen=True)
class Action:
    op: str
    dst: int = 0
    src1: int = 0
    src2: int = 0
    imm: int = 0

    def __post_init__(self):
        if self.op not in OP_INDEX:
            raise ValueError(f"unknown operation {self.op!r}")

    def to_dict(self) -> dict:
        return {"op": self.op, "dst": self.dst, "src1": self.src1,
                "src2": self.src2, "imm": self.imm}

    @classmethod
    def from_dict(cls, value: dict) -> "Action":
        return cls(**value)


class VMFault(RuntimeError):
    """A sandbox violation or malformed executable action."""


class Machine:
    def __init__(self, regs: Iterable[int] | None = None,
                 memory: Iterable[int] | None = None):
        self.regs = np.zeros(N_REGS, dtype=np.uint32)
        self.memory = np.zeros(MEM_WORDS, dtype=np.uint32)
        if regs is not None:
            values = list(regs)
            if len(values) != N_REGS:
                raise ValueError("expected 16 registers")
            self.regs[:] = np.asarray([u32(x) for x in values], dtype=np.uint32)
        if memory is not None:
            values = list(memory)
            if len(values) != MEM_WORDS:
                raise ValueError("expected 64 memory words")
            self.memory[:] = np.asarray([u32(x) for x in values], dtype=np.uint32)
        self.pc = 0
        self.steps = 0
        self.halted = False
        self.last_op = -1
        self.last_fault = False

    def clone(self) -> "Machine":
        other = Machine(self.regs, self.memory)
        other.pc = self.pc
        other.steps = self.steps
        other.halted = self.halted
        other.last_op = self.last_op
        other.last_fault = self.last_fault
        return other

    def _reg(self, index: int) -> int:
        if not 0 <= index < N_REGS:
            raise VMFault(f"register out of range: {index}")
        return int(self.regs[index])

    def _address(self, address: int) -> int:
        offset = address - MEM_BASE
        if offset < 0 or offset + 4 > MEM_WORDS * 4 or offset % 4:
            raise VMFault(f"unaligned or out-of-sandbox address: 0x{address:x}")
        return offset // 4

    def _set_reg(self, index: int, value: int) -> None:
        if not 0 <= index < N_REGS:
            raise VMFault(f"register out of range: {index}")
        self.regs[index] = u32(value)

    def _next_pc(self, pc: int) -> None:
        if not 0 <= pc < MAX_PC:
            raise VMFault(f"program counter out of bounds: {pc}")
        self.pc = pc

    def step(self, action: Action) -> None:
        if self.halted:
            raise VMFault("cannot execute after HALT")
        if self.steps >= MAX_PC:
            raise VMFault("execution step limit")
        op = action.op
        next_pc = self.pc + 1
        # Validate all fields and memory before mutating architectural state.
        if op == "CONST":
            if not -2048 <= action.imm <= 2047:
                raise VMFault("CONST immediate outside signed 12-bit range")
            self._reg(action.dst)
        elif op in BINARY_OPS:
            self._reg(action.dst); self._reg(action.src1); self._reg(action.src2)
        elif op == "LOAD":
            self._reg(action.dst)
            index = self._address(self._reg(action.src1))
        elif op == "STORE":
            self._reg(action.src1); self._reg(action.src2)
            index = self._address(self._reg(action.src1))
        elif op == "BRANCH":
            self._reg(action.src1)
            if not -128 <= action.imm <= 127:
                raise VMFault("BRANCH offset outside signed 8-bit range")
            target = self.pc + action.imm if self._reg(action.src1) != 0 else self.pc + 1
            if not 0 <= target < MAX_PC:
                raise VMFault(f"branch target out of bounds: {target}")
            next_pc = target
        elif op == "HALT":
            pass
        else:  # pragma: no cover - Action already validates the mnemonic.
            raise VMFault(op)

        if op == "CONST":
            self._set_reg(action.dst, action.imm)
        elif op in ("ADD", "SUB", "AND", "OR", "XOR", "SHL", "SHR", "EQ", "LT"):
            a, b = self._reg(action.src1), self._reg(action.src2)
            if op == "ADD": value = a + b
            elif op == "SUB": value = a - b
            elif op == "AND": value = a & b
            elif op == "OR": value = a | b
            elif op == "XOR": value = a ^ b
            elif op == "SHL": value = a << (b & 31)
            elif op == "SHR": value = a >> (b & 31)
            elif op == "EQ": value = int(a == b)
            else: value = int(s32(a) < s32(b))
            self._set_reg(action.dst, value)
        elif op == "LOAD":
            self._set_reg(action.dst, int(self.memory[index]))
        elif op == "STORE":
            self.memory[index] = u32(self._reg(action.src2))

        self.last_op = OP_INDEX[op]
        self.last_fault = False
        self.steps += 1
        if op == "HALT":
            self.halted = True
            self.pc = next_pc
        else:
            self._next_pc(next_pc)

    def run(self, program: list[Action], max_steps: int = MAX_PC) -> "Machine":
        for _ in range(max_steps):
            if self.halted:
                return self
            if not 0 <= self.pc < len(program):
                raise VMFault(f"PC {self.pc} is outside the {len(program)}-action program")
            self.step(program[self.pc])
        raise VMFault(f"program did not halt in {max_steps} steps")

    def state_dict(self) -> dict:
        return {"regs": [int(x) for x in self.regs],
                "memory": [int(x) for x in self.memory], "pc": self.pc,
                "steps": self.steps, "halted": self.halted,
                "last_op": self.last_op, "last_fault": self.last_fault}
