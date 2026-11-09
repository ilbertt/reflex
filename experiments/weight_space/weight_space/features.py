"""Shared, generic machine-state features (no protocol-phase label)."""
from __future__ import annotations

import numpy as np

from .actions import OPERATIONS
from .sandbox import STATUS_INDEX, SyscallSandbox

PC_SLOTS = 16
N_FEATURES = 65


def _u32_to_float(v: int) -> float:
    return float((v & 0xFFFFFFFF) / 2**32)


def extract_features(env: SyscallSandbox) -> np.ndarray:
    """Encode PC, operation, status, registers, result and valid buffer bytes.

    PC is represented as a generic instruction-slot one-hot, not as a ground
    truth protocol state. The controller must learn/program the transitions.
    """
    s = env.scenario
    x = np.zeros(N_FEATURES, dtype=np.float32)
    slot = env.pc_slot
    if 0 <= slot < PC_SLOTS:
        x[slot] = 1.0
    x[PC_SLOTS + OPERATIONS.index(s.op)] = 1.0
    x[20 + STATUS_INDEX[env.last_status]] = 1.0
    x[25:57] = [_u32_to_float(env.cpu.reg(i)) for i in range(32)]
    # Signed previous result normalized by the requested count (or 1).
    x[57] = float(np.clip(env.previous_result / max(1, s.length), -2.0, 2.0))
    try:
        data = env.cpu.mem_read(env.cpu.reg(21), 4)
        x[58:62] = np.frombuffer(data, dtype=np.uint8).astype(np.float32) / 255.0
        x[62] = 1.0
    except Exception:
        pass
    try:
        x[63] = _u32_to_float(env.cpu.mem_word(env.cpu.pc))
    except Exception:
        x[63] = 0.0
    x[64] = float(env.halted)
    return x


def feature_name(index: int) -> str:
    if index < 16:
        return f"pc_slot_{index}"
    if index < 20:
        return f"op_{OPERATIONS[index - 16]}"
    if index < 25:
        return f"status_{tuple(STATUS_INDEX)[index - 20]}"
    if index < 57:
        return f"x{index - 25}"
    return ("previous_result_scaled", "buffer_byte_0", "buffer_byte_1",
            "buffer_byte_2", "buffer_byte_3", "buffer_valid", "fetch_word", "halted")[index - 57]
