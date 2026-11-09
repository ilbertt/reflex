"""Shared task/state observations and executable field targets."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from reflex.riscv import PROGRAM_START, Rv32i, reg_const
from .programs import COMPONENT_INDEX, Scenario
from .rv32 import identity_allocation, lower_program
from .vm import Action, Machine, OP_INDEX, OPS

MAX_COMPONENTS = 3
MAX_ARGS = 4
SLOT_PAD = 32


def task_arrays(scenario: Scenario, rv32: bool = False,
                allocation: dict[int, int] | None = None) -> dict[str, np.ndarray]:
    allocation = allocation or identity_allocation()
    components = np.zeros(MAX_COMPONENTS, dtype=np.int64)
    args = np.full((MAX_COMPONENTS, MAX_ARGS), SLOT_PAD, dtype=np.int64)
    outputs = np.full(MAX_COMPONENTS, SLOT_PAD, dtype=np.int64)
    params = np.zeros(MAX_COMPONENTS, dtype=np.int64)
    mask = np.zeros(MAX_COMPONENTS, dtype=np.float32)
    for i, name in enumerate(scenario.components):
        components[i] = COMPONENT_INDEX[name]
        mapped = [allocation[x] for x in scenario.args[i]] if rv32 else list(scenario.args[i])
        args[i, :len(mapped)] = mapped
        outputs[i] = allocation[scenario.outputs[i]] if rv32 else scenario.outputs[i]
        params[i] = scenario.params[i]
        mask[i] = 1
    return {"components": components, "args": args, "outputs": outputs,
            "params": params, "mask": mask}


def ncm_observation(machine: Machine) -> tuple[np.ndarray, np.ndarray]:
    values = np.concatenate([machine.regs, machine.memory,
                             np.asarray([machine.pc], dtype=np.uint32)]).astype(np.int64)
    feedback = np.zeros(18, dtype=np.float32)
    if machine.last_op >= 0:
        feedback[machine.last_op] = 1
    feedback[16] = machine.halted
    feedback[17] = machine.last_fault
    return values, feedback


def rv_observation(cpu: Rv32i, last_op: int = -1, fault: bool = False) -> tuple[np.ndarray, np.ndarray]:
    regs = [cpu.reg(i) for i in range(32)]
    memory = np.frombuffer(cpu.mem_read(0x5000, 64 * 4), dtype="<u4")
    action_pc = (cpu.pc - PROGRAM_START) // 4
    values = np.asarray(regs + memory.tolist() + [action_pc], dtype=np.int64)
    feedback = np.zeros(18, dtype=np.float32)
    if last_op >= 0:
        feedback[last_op] = 1
    feedback[17] = fault
    return values, feedback


def action_target(action: Action) -> np.ndarray:
    const = action.imm & 0xFFF if action.op == "CONST" else 0
    branch = action.imm if action.op == "BRANCH" else 0
    return np.asarray([OP_INDEX[action.op], action.dst, action.src1,
                       action.src2, const, branch], dtype=np.int64)


RV_OPS = ("ADDI", "ADD", "SUB", "AND", "OR", "XOR", "SLL", "SRL",
          "SLT", "LW", "SW", "BNE", "JAL")
RV_OP_INDEX = {op: i for i, op in enumerate(RV_OPS)}


@dataclass(frozen=True)
class RVFields:
    op: str
    dst: int = 0
    src1: int = 0
    src2: int = 0
    imm: int = 0


def rv_target(action: Action, allocation: dict[int, int] | None = None) -> tuple[RVFields, np.ndarray]:
    allocation = allocation or identity_allocation()
    names = {"CONST": "ADDI", "ADD": "ADD", "SUB": "SUB", "AND": "AND",
             "OR": "OR", "XOR": "XOR", "SHL": "SLL", "SHR": "SRL", "LT": "SLT",
             "LOAD": "LW", "STORE": "SW", "BRANCH": "BNE", "HALT": "JAL"}
    if action.op == "EQ":
        raise ValueError("EQ is excluded from the one-word RV32I comparison")
    op = names[action.op]
    fields = RVFields(op, allocation[action.dst] if action.dst in allocation else 0,
                      allocation[action.src1] if action.src1 in allocation else 0,
                      allocation[action.src2] if action.src2 in allocation else 0,
                      action.imm if op == "ADDI" else 4 * action.imm if op == "BNE" else 0)
    # Fields irrelevant to an instruction are canonical zero, preventing dummy
    # NCM defaults from becoming physical register references.
    if op in ("ADDI", "LW"): fields = RVFields(op, fields.dst, fields.src1 if op == "LW" else 0, 0, fields.imm)
    if op == "SW": fields = RVFields(op, 0, fields.src1, fields.src2)
    if op == "BNE": fields = RVFields(op, 0, fields.src1, 0, fields.imm)
    if op == "JAL": fields = RVFields(op)
    const = fields.imm & 0xFFF if op == "ADDI" else 0
    branch = fields.imm if op == "BNE" else 0
    target = np.asarray([RV_OP_INDEX[op], fields.dst, fields.src1, fields.src2,
                         const, branch], dtype=np.int64)
    return fields, target


def ncm_trace(scenario: Scenario) -> dict[str, np.ndarray]:
    machine = scenario.initial_machine()
    values, feedback, targets = [], [], []
    for _ in range(256):
        if machine.halted: break
        value, fb = ncm_observation(machine)
        values.append(value); feedback.append(fb)
        action = scenario.program[machine.pc]
        targets.append(action_target(action))
        machine.step(action)
    if not scenario.verify(machine):
        raise AssertionError(scenario.scenario_id)
    return {"values": np.stack(values), "feedback": np.stack(feedback),
            "targets": np.stack(targets)}


def rv32_trace(scenario: Scenario) -> dict[str, np.ndarray]:
    allocation = identity_allocation()
    words, _ = lower_program(scenario.program, allocation)
    if len(words) != len(scenario.program):
        raise ValueError("main RV32I traces require one-to-one lowering")
    cpu = Rv32i(); cpu.load_program(b"".join(int(w).to_bytes(4, "little") for w in words))
    for virtual, physical in allocation.items():
        cpu.uc.reg_write(reg_const(physical), scenario.initial_regs[virtual])
    cpu.uc.mem_write(0x5000, np.asarray(scenario.initial_memory, dtype=np.uint32).tobytes())
    values, feedback, targets = [], [], []
    last_op = -1
    for _ in range(256):
        action_pc = (cpu.pc - PROGRAM_START) // 4
        if not 0 <= action_pc < len(scenario.program):
            raise AssertionError("RV reference PC outside program")
        action = scenario.program[action_pc]
        if action.op == "HALT":
            value, fb = rv_observation(cpu, last_op)
            values.append(value); feedback.append(fb)
            _, target = rv_target(action, allocation); targets.append(target)
            break
        value, fb = rv_observation(cpu, last_op)
        values.append(value); feedback.append(fb)
        fields, target = rv_target(action, allocation); targets.append(target)
        cpu.step(); last_op = RV_OP_INDEX[fields.op]
    return {"values": np.stack(values), "feedback": np.stack(feedback),
            "targets": np.stack(targets)}


def make_trace(scenario: Scenario, kind: str) -> dict[str, np.ndarray]:
    return rv32_trace(scenario) if kind == "rv32" else ncm_trace(scenario)
