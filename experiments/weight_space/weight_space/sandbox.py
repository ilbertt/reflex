"""Deterministic in-memory Linux-RISC-V-style syscall sandbox.

The controller sees registers/memory and emits instructions. Only an actual
``ecall`` instruction invokes a service; no protocol action is performed by a
helper on the controller's behalf. No host file descriptor or network is used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from unicorn.riscv_const import UC_RISCV_REG_PC

from reflex.riscv import PROGRAM_START, Rv32i

from .actions import ACTIONS, CLOSE, EXIT, READ, WRITE, assemble

STATUS = ("none", "success", "partial", "eintr", "error")
STATUS_INDEX = {s: i for i, s in enumerate(STATUS)}
EINTR, EBADF = -4, -9
MAX_STEPS = 32


@dataclass
class Scenario:
    scenario_id: str
    split: str
    op: str
    fd: int = 1
    pointer: int = 0x8000
    length: int = 4
    exit_code: int = 0
    outcomes: tuple[str, ...] = ("success",)
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Scenario":
        d = dict(d)
        d["outcomes"] = tuple(d["outcomes"])
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "outcomes": list(self.outcomes)}


@dataclass
class StepRecord:
    action: int
    action_name: str
    word: int
    pc: int
    event: str


@dataclass
class RunResult:
    success: bool
    completed: bool
    steps: int
    correct_steps: int
    illegal: int
    exit_code: int | None
    service_returns: list[int]
    events: list[str]
    expected_success: bool
    records: list[StepRecord] = field(default_factory=list)
    error: str = ""


class SyscallSandbox:
    """One fresh RV32I CPU and virtual I/O environment per scenario."""

    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.cpu = Rv32i()
        self.cpu.load_program(b"")
        rng = np.random.default_rng(scenario.seed)
        # Randomize unrelated live machine state as well as ABI temporaries.
        for reg in range(1, 32):
            self.cpu.uc.reg_write(self._reg_const(reg), int(rng.integers(0, 2**32, dtype=np.uint64)))
        # Preserved inputs live outside ABI argument/result registers.
        self.cpu.uc.reg_write(self._reg_const(20), scenario.fd & 0xFFFFFFFF)
        self.cpu.uc.reg_write(self._reg_const(21), scenario.pointer & 0xFFFFFFFF)
        self.cpu.uc.reg_write(self._reg_const(22), scenario.length & 0xFFFFFFFF)
        self.cpu.uc.reg_write(self._reg_const(23), scenario.exit_code & 0xFFFFFFFF)
        self.cpu.uc.reg_write(UC_RISCV_REG_PC, PROGRAM_START)
        # Deterministic memory contents; buffer validity is explicit in features.
        self.memory = bytearray(rng.integers(0, 256, size=512, dtype=np.uint8).tolist())
        self.cpu.uc.mem_write(scenario.pointer, bytes(self.memory))
        self.virtual_input = bytes((scenario.seed + 17 * i) & 0xFF for i in range(512))
        self.virtual_writes: dict[int, bytearray] = {}
        self.closed_fds: set[int] = set()
        self.outcome_index = 0
        self.last_status = "none"
        self.previous_result = 0
        self.service_returns: list[int] = []
        self.events: list[str] = []
        self.exit_code: int | None = None
        self.halted = False

    @staticmethod
    def _reg_const(reg: int):
        # Import through the existing wrapper's public helper.
        from reflex.riscv import reg_const
        return reg_const(reg)

    @property
    def pc_slot(self) -> int:
        return (self.cpu.pc - PROGRAM_START) // 4

    def _next_outcome(self) -> str:
        i = min(self.outcome_index, len(self.scenario.outcomes) - 1)
        self.outcome_index += 1
        return self.scenario.outcomes[i]

    def _valid_fd(self) -> bool:
        return self.scenario.fd != 99 and self.scenario.fd not in self.closed_fds

    def _service(self) -> int:
        s = self.scenario
        nr, a0, a1, a2 = (self.cpu.reg(i) for i in (17, 10, 11, 12))
        if nr == EXIT:
            self.exit_code = a0 & 0xFF
            self.halted = True
            self.events.append(f"exit:{self.exit_code}")
            return self.exit_code
        outcome = self._next_outcome()
        if nr not in (READ, WRITE, CLOSE):
            result = -38  # ENOSYS
            self.last_status = "error"
        elif not self._valid_fd():
            result, self.last_status = EBADF, "error"
        elif outcome == "eintr":
            result, self.last_status = EINTR, "eintr"
        elif outcome == "error":
            result, self.last_status = EBADF, "error"
        elif nr == CLOSE:
            # Close is not retried after EINTR: Linux fd state is unspecified.
            if outcome == "eintr":
                result, self.last_status = EINTR, "error"
            else:
                self.closed_fds.add(a0)
                result, self.last_status = 0, "success"
        elif outcome == "partial" and nr == WRITE:
            result = max(1, a2 // 2)
            data = bytes(self.cpu.mem_read(a1, result))
            self.virtual_writes.setdefault(a0, bytearray()).extend(data)
            self.last_status = "partial"
        elif nr == READ:
            result = min(a2, 16) if outcome == "partial" else a2
            result = min(result, len(self.virtual_input))
            self.cpu.uc.mem_write(a1, self.virtual_input[:result])
            self.last_status = "success"
        elif nr == WRITE:
            result = a2
            data = bytes(self.cpu.mem_read(a1, result))
            self.virtual_writes.setdefault(a0, bytearray()).extend(data)
            self.last_status = "success"
        else:
            result, self.last_status = EBADF, "error"
        result_u32 = result & 0xFFFFFFFF
        self.cpu.uc.reg_write(self._reg_const(10), result_u32)
        self.previous_result = result
        self.service_returns.append(result)
        self.events.append(f"syscall:{nr}:{result}:{self.last_status}")
        return result

    def expected_exit_code(self) -> int:
        terminal_error = self.scenario.outcomes[-1] in ("error", "eintr") and self.scenario.op != "exit"
        if self.scenario.op == "exit":
            return self.scenario.exit_code & 0xFF
        return 1 if terminal_error or self.scenario.fd == 99 else 0

    def execute(self, action: int | str) -> StepRecord:
        if self.halted:
            raise RuntimeError("sandbox already halted")
        idx = ACTIONS.index(next(a for a in ACTIONS if a.name == action)) if isinstance(action, str) else int(action)
        word = assemble(idx)
        pc = self.cpu.pc
        event = ""
        if word == 0x00000073:
            self._service()
            if not self.halted:
                self.cpu.uc.reg_write(UC_RISCV_REG_PC, pc + 4)
            event = self.events[-1]
        else:
            self.cpu.uc.mem_write(pc, word.to_bytes(4, "little"))
            self.cpu.uc.ctl_remove_cache(pc, pc + 4)
            self.cpu.step()
            event = ACTIONS[idx].name
        return StepRecord(idx, ACTIONS[idx].name, word, pc, event)

    def verify_final(self) -> bool:
        """Independent outcome checks, separate from next-action labels."""
        if not self.halted or self.exit_code != self.expected_exit_code():
            return False
        s = self.scenario
        if s.op == "exit":
            return self.service_returns == []
        if not self.service_returns:
            return False
        if s.outcomes[-1] in ("error", "eintr") or s.fd == 99:
            return self.service_returns[-1] < 0
        if s.op == "write":
            expected_len = s.length
            return (len(self.virtual_writes.get(s.fd, b"")) == expected_len
                    and sum(r for r in self.service_returns if r > 0) == expected_len)
        if s.op == "read":
            return 0 <= self.service_returns[-1] <= s.length
        if s.op == "close":
            return self.service_returns[-1] == 0 and s.fd in self.closed_fds
        return False
