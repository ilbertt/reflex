"""Raw-state, relocated, multi-syscall RV32I sandbox for Experiment 2."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from unicorn.riscv_const import UC_RISCV_REG_PC

from reflex.riscv import Rv32i, reg_const

OPS = ("read", "write", "close")
NR = {"read": 63, "write": 64, "close": 56, "exit": 93}
EINTR, EBADF = -4, -9
MAX_STEPS = 48


@dataclass
class Scenario:
    scenario_id: str
    split: str
    ops: tuple[str, str]
    fd: int
    pointer: int
    length: int
    outcomes: tuple[str, ...]
    pc_start: int
    seed: int

    @classmethod
    def from_dict(cls, d):
        d = dict(d); d["ops"] = tuple(d["ops"]); d["outcomes"] = tuple(d["outcomes"])
        return cls(**d)

    def to_dict(self):
        return {**self.__dict__, "ops": list(self.ops), "outcomes": list(self.outcomes)}


class RawSandbox:
    def __init__(self, s: Scenario):
        self.s = s
        self.cpu = Rv32i(); self.cpu.load_program(b"")
        rng = np.random.default_rng(s.seed)
        for r in range(1, 32):
            self.cpu.uc.reg_write(reg_const(r), int(rng.integers(0, 2**32, dtype=np.uint64)))
        for r, v in ((20, s.fd), (21, s.pointer), (22, s.length)):
            self.cpu.uc.reg_write(reg_const(r), v & 0xFFFFFFFF)
        self.cpu.uc.reg_write(UC_RISCV_REG_PC, s.pc_start)
        self.cpu.uc.mem_write(s.pointer, bytes(rng.integers(0, 256, size=512, dtype=np.uint8).tolist()))
        self.input = bytes((s.seed + i * 17) & 255 for i in range(512))
        self.writes: dict[int, bytearray] = {}
        self.closed: set[int] = set()
        self.outcome_index = 0
        self.previous_result = 0
        self.last_ecall = False
        self.last_fault = False
        self.returns: list[int] = []
        self.write_returns: list[int] = []
        self.events: list[str] = []
        self.exit_code: int | None = None
        self.halted = False

    def _outcome(self):
        i = min(self.outcome_index, len(self.s.outcomes) - 1)
        self.outcome_index += 1
        return self.s.outcomes[i]

    def _valid_fd(self, fd):
        return fd != 99 and fd not in self.closed

    def expected_exit(self):
        return 1 if self.s.outcomes[-1] in ("error", "eintr") or self.s.fd == 99 else 0

    def _service(self):
        nr, a0, a1, a2 = (self.cpu.reg(i) for i in (17, 10, 11, 12))
        self.last_ecall = True
        if nr == NR["exit"]:
            self.exit_code = a0 & 255; self.halted = True
            self.events.append(f"exit:{self.exit_code}"); return
        outcome = self._outcome()
        result = -38
        if not self._valid_fd(a0):
            result = EBADF
        elif outcome == "eintr": result = EINTR
        elif outcome == "error": result = EBADF
        elif nr == NR["close"]:
            self.closed.add(a0); result = 0
        elif outcome == "partial" and nr == NR["write"]:
            result = max(1, a2 // 2)
            self.writes.setdefault(a0, bytearray()).extend(bytes(self.cpu.mem_read(a1, result)))
        elif nr == NR["read"]:
            result = min(a2, 16) if outcome == "partial" else a2
            self.cpu.uc.mem_write(a1, self.input[:result])
        elif nr == NR["write"]:
            result = a2
            self.writes.setdefault(a0, bytearray()).extend(bytes(self.cpu.mem_read(a1, result)))
        else: result = EBADF
        self.cpu.uc.reg_write(reg_const(10), result & 0xFFFFFFFF)
        self.previous_result = result; self.returns.append(result)
        if nr == NR["write"]: self.write_returns.append(result)
        self.events.append(f"syscall:{nr}:{result}")

    def execute(self, word: int):
        if self.halted: raise RuntimeError("halted")
        pc = self.cpu.pc
        self.last_ecall = False; self.last_fault = False
        if word == 0x73:
            self._service()
            if not self.halted: self.cpu.uc.reg_write(UC_RISCV_REG_PC, pc + 4)
        else:
            self.cpu.uc.mem_write(pc, int(word & 0xFFFFFFFF).to_bytes(4, "little"))
            self.cpu.uc.ctl_remove_cache(pc, pc + 4)
            try: self.cpu.step()
            except Exception:
                self.last_fault = True; raise
        return pc

    def verify_final(self):
        if not self.halted or self.exit_code != self.expected_exit(): return False
        if self.expected_exit() == 1: return bool(self.returns and self.returns[-1] < 0)
        expected_write_bytes = 0
        remaining = self.s.length
        outcome_index = 0
        for op in self.s.ops:
            outcome = self.s.outcomes[outcome_index]; outcome_index += 1
            if op == "write":
                expected_write_bytes += remaining
                if outcome == "partial": remaining -= max(1, remaining // 2)
                if outcome in ("partial", "eintr"): outcome_index += 1
            elif outcome == "eintr" and op == "read": outcome_index += 1
            if outcome == "error" or (outcome == "eintr" and op == "close"): break
        if sum(r for r in self.write_returns if r > 0) != expected_write_bytes: return False
        if len(self.writes.get(self.s.fd, b"")) != expected_write_bytes: return False
        if "close" in self.s.ops and self.s.fd not in self.closed: return False
        return True
