"""Structured, always-assemblable actions for the syscall benchmark."""
from __future__ import annotations

from dataclasses import dataclass

from reflex.riscv import add, addi, sub

# Linux RISC-V syscall numbers.
READ, WRITE, CLOSE, EXIT = 63, 64, 56, 93
OPERATIONS = ("read", "write", "close", "exit")
SYSCALL_NUMBER = {"read": READ, "write": WRITE, "close": CLOSE, "exit": EXIT}
ECALL_WORD = 0x00000073


@dataclass(frozen=True)
class Action:
    name: str
    word: int


def _actions() -> tuple[Action, ...]:
    return (
        Action("copy_a0_fd", addi(10, 20, 0)),
        Action("copy_a1_buf", addi(11, 21, 0)),
        Action("copy_a2_len", addi(12, 22, 0)),
        Action("copy_a0_exit_code", addi(10, 23, 0)),
        Action("set_a7_read", addi(17, 0, READ)),
        Action("set_a7_write", addi(17, 0, WRITE)),
        Action("set_a7_close", addi(17, 0, CLOSE)),
        Action("set_a7_exit", addi(17, 0, EXIT)),
        Action("ecall", ECALL_WORD),
        Action("exit_success", addi(10, 0, 0)),
        Action("exit_failure", addi(10, 0, 1)),
        Action("advance_buf", add(21, 21, 10)),
        Action("reduce_len", sub(22, 22, 10)),
    )


ACTIONS = _actions()
ACTION_INDEX = {a.name: i for i, a in enumerate(ACTIONS)}
N_ACTIONS = len(ACTIONS)


def assemble(action: int | str) -> int:
    """Assemble one action. There is no text generation or parsing path."""
    idx = ACTION_INDEX[action] if isinstance(action, str) else int(action)
    if not 0 <= idx < N_ACTIONS:
        raise ValueError(f"unknown action {action}")
    return ACTIONS[idx].word & 0xFFFFFFFF
