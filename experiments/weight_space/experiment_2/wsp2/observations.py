"""Identical raw observations for every controller; no protocol-phase inputs."""
from __future__ import annotations

import numpy as np

from .machine import OPS, RawSandbox

N_OBS = 60
# Indices used by the neural event layer.
RESULT, LAST_ECALL, FAULT = 51, 52, 53
GOAL1, GOAL2 = 54, 57


def observe(env: RawSandbox) -> np.ndarray:
    x = np.zeros(N_OBS, dtype=np.float32)
    # Invertible scaling only: task-argument registers use the same 0..511 scale
    # as raw syscall counts; all other registers use full uint32 scaling.
    x[:32] = [env.cpu.reg(r) / (512 if 20 <= r <= 23 else 2**32) for r in range(32)]
    x[32] = env.cpu.pc / 2**32
    for base, addr in ((33, env.cpu.reg(21)), (41, env.cpu.pc)):
        try:
            x[base:base + 8] = np.frombuffer(env.cpu.mem_read(addr, 8), dtype=np.uint8) / 255.0
            x[49 if base == 33 else 50] = 1.0
        except Exception:
            pass
    # Signed result is intentionally raw. No partial/full/EINTR/status label.
    x[RESULT] = float(env.previous_result)
    x[LAST_ECALL] = float(env.last_ecall)
    x[FAULT] = float(env.last_fault)
    for base, op in ((GOAL1, env.s.ops[0]), (GOAL2, env.s.ops[1])):
        x[base + OPS.index(op)] = 1.0
    return x
