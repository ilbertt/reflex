"""Deterministic NCM→RV32I lowering and Unicorn differential validation.

Every operation used by the learned-program benchmark lowers to exactly one
RV32I instruction. EQ lowers to XOR; SLTIU (two instructions) and is therefore
covered by backend tests but excluded from the controlled main comparison.
The backend performs no algorithm selection or synthesis.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import random

import numpy as np
from unicorn.riscv_const import UC_RISCV_REG_PC

from reflex.riscv import (
    DATA_BASE, PROGRAM_START, Rv32i, add, addi, and_, bne, i_type, jal, lw,
    or_, pack, r_type, sll, slt, sub, sw, xor_,
)
from .vm import Action, Machine, MEM_BASE, MEM_WORDS, N_REGS, u32


def srl(rd: int, rs1: int, rs2: int) -> int:
    return r_type(0x33, rd, 0b101, rs1, rs2, 0)


def sltiu(rd: int, rs1: int, imm: int) -> int:
    return i_type(0x13, rd, 0b011, rs1, imm)


def identity_allocation() -> dict[int, int]:
    return {virtual: virtual + 1 for virtual in range(N_REGS)}


def lower_program(program: list[Action] | tuple[Action, ...],
                  allocation: dict[int, int] | None = None) -> tuple[list[int], dict[int, int]]:
    allocation = allocation or identity_allocation()
    if sorted(allocation) != list(range(N_REGS)):
        raise ValueError("allocation must assign every virtual slot")
    physical = list(allocation.values())
    if len(set(physical)) != N_REGS or any(not 1 <= r <= 31 for r in physical):
        raise ValueError("physical allocation must be a bijection onto nonzero RV32I registers")
    lengths = [2 if a.op == "EQ" else 1 for a in program]
    starts = np.cumsum([0] + lengths[:-1]).tolist()

    def r(a: int) -> int:
        if a not in allocation:
            raise ValueError(f"unallocated virtual register {a}")
        return allocation[a]

    words: list[int] = []
    for pc, action in enumerate(program):
        op = action.op
        if op == "CONST": emitted = [addi(r(action.dst), 0, action.imm)]
        elif op == "ADD": emitted = [add(r(action.dst), r(action.src1), r(action.src2))]
        elif op == "SUB": emitted = [sub(r(action.dst), r(action.src1), r(action.src2))]
        elif op == "AND": emitted = [and_(r(action.dst), r(action.src1), r(action.src2))]
        elif op == "OR": emitted = [or_(r(action.dst), r(action.src1), r(action.src2))]
        elif op == "XOR": emitted = [xor_(r(action.dst), r(action.src1), r(action.src2))]
        elif op == "SHL": emitted = [sll(r(action.dst), r(action.src1), r(action.src2))]
        elif op == "SHR": emitted = [srl(r(action.dst), r(action.src1), r(action.src2))]
        elif op == "LT": emitted = [slt(r(action.dst), r(action.src1), r(action.src2))]
        elif op == "LOAD": emitted = [lw(r(action.dst), r(action.src1), 0)]
        elif op == "STORE": emitted = [sw(r(action.src2), r(action.src1), 0)]
        elif op == "BRANCH":
            target_action = pc + action.imm
            if not 0 <= target_action < len(program):
                raise ValueError(f"branch at {pc} targets outside program: {target_action}")
            byte_offset = 4 * (starts[target_action] - starts[pc])
            emitted = [bne(r(action.src1), 0, byte_offset)]
        elif op == "HALT": emitted = [jal(0, 0)]
        elif op == "EQ":
            emitted = [xor_(r(action.dst), r(action.src1), r(action.src2)),
                       sltiu(r(action.dst), r(action.dst), 1)]
        else: raise ValueError(op)
        words.extend(emitted)
    return words, starts


def run_lowered(program: list[Action] | tuple[Action, ...], initial: Machine,
                allocation: dict[int, int] | None = None,
                max_steps: int = 512) -> tuple[Machine, int]:
    allocation = allocation or identity_allocation()
    words, _ = lower_program(program, allocation)
    cpu = Rv32i()
    cpu.load_program(pack(*words))
    from reflex.riscv import reg_const
    for virtual, physical in allocation.items():
        cpu.uc.reg_write(reg_const(physical), int(initial.regs[virtual]))
    cpu.uc.mem_write(MEM_BASE, np.asarray(initial.memory, dtype=np.uint32).tobytes())
    steps = 0
    while steps < max_steps + 32:  # EQ expansion can execute one extra word per VM action.
        word = cpu.fetch()
        cpu.step(); steps += 1
        if word == 0x0000006F:
            break
    else:
        raise RuntimeError("lowered program did not halt")
    result = Machine()
    result.regs[:] = [cpu.reg(allocation[v]) for v in range(N_REGS)]
    result.memory[:] = np.frombuffer(cpu.mem_read(MEM_BASE, MEM_WORDS * 4), dtype="<u4")
    result.halted = True
    return result, steps


def differential(program: list[Action] | tuple[Action, ...], initial: Machine,
                 allocation: dict[int, int] | None = None) -> bool:
    expected = initial.clone(); executed_eq = 0
    for _ in range(256):
        if expected.halted: break
        action = program[expected.pc]
        executed_eq += action.op == "EQ"
        expected.step(action)
    if not expected.halted: raise RuntimeError("VM reference did not halt")
    actual, rv_steps = run_lowered(program, initial, allocation)
    # Each executed EQ expands to two RV32I words; every other action is 1:1.
    expected_rv_steps = expected.steps + executed_eq
    return (np.array_equal(expected.regs, actual.regs) and
            np.array_equal(expected.memory, actual.memory) and actual.halted and
            rv_steps == expected_rv_steps)


def _random_program(rng: random.Random, index: int) -> tuple[list[Action], Machine]:
    """Random valid straight-line/bit/memory programs plus deterministic loops."""
    regs = [u32(rng.getrandbits(32)) for _ in range(N_REGS)]
    memory = [u32(rng.getrandbits(32)) for _ in range(MEM_WORDS)]
    initial = Machine(regs, memory)
    program: list[Action] = []
    # Addresses are constructed through CONST only within the signed 12-bit
    # domain in generated tasks; here initialize two slots to absolute pointers.
    initial.regs[14] = MEM_BASE + 4 * (index % 32)
    initial.regs[15] = MEM_BASE + 4 * ((index * 7 + 3) % 32)
    ops = ("ADD", "SUB", "AND", "OR", "XOR", "SHL", "SHR", "EQ", "LT")
    for _ in range(12):
        op = ops[rng.randrange(len(ops))]
        program.append(Action(op, rng.randrange(14), rng.randrange(N_REGS), rng.randrange(N_REGS)))
    program.extend([Action("LOAD", 3, src1=14), Action("STORE", src1=15, src2=3),
                    Action("EQ", 5, 3, 3), Action("LT", 6, 3, 4)])
    # Exercise taken/non-taken forward and backward branches with a three-count loop.
    program.extend([Action("CONST", 7, imm=3), Action("CONST", 8, imm=1),
                    Action("SUB", 7, 7, 8), Action("BRANCH", src1=7, imm=-2),
                    Action("HALT")])
    return program, initial


def run_differential_suite(out: str | Path | None = None, random_programs: int = 128,
                           generated_root: str | Path | None = None, generated_programs: int = 64) -> dict:
    rng = random.Random(90210)
    mismatches = []
    eq_cases = 0
    for index in range(random_programs):
        program, initial = _random_program(rng, index)
        allocation_list = list(range(1, 32)); rng.shuffle(allocation_list)
        allocation = {v: allocation_list[v] for v in range(N_REGS)}
        eq_cases += sum(a.op == "EQ" for a in program)
        if not differential(program, initial, allocation):
            mismatches.append(index)
    generated_mismatches = []
    if generated_root is not None:
        from .programs import load_split
        scenarios = []
        for split in ("val", "test", "ood"):
            scenarios.extend(load_split(generated_root, split))
        for index, scenario in enumerate(scenarios[:generated_programs]):
            allocation_list = list(range(1, 32)); rng.shuffle(allocation_list)
            allocation = {v: allocation_list[v] for v in range(N_REGS)}
            if not differential(scenario.program, scenario.initial_machine(), allocation):
                generated_mismatches.append(scenario.scenario_id)
    result = {"random_programs": random_programs,
              "matched": random_programs - len(mismatches),
              "mismatch_indices": mismatches, "eq_actions": eq_cases,
              "generated_programs": generated_programs if generated_root is not None else 0,
              "generated_matched": generated_programs - len(generated_mismatches) if generated_root is not None else 0,
              "generated_mismatches": generated_mismatches,
              "allocation": "random bijection, virtual 0..15 -> nonzero physical registers",
              "semantics": ["uint32 overflow", "signed LT", "logical SHR", "masked shifts",
                            "EQ lowering", "aligned LOAD/STORE", "taken/loop branches", "HALT"]}
    result["success"] = not mismatches and not generated_mismatches
    if out:
        path = Path(out); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    print(json.dumps(run_differential_suite(
        "experiments/neural_compute_machine/results/rv32_differential.json",
        generated_root="experiments/neural_compute_machine/results/data"), indent=2))
