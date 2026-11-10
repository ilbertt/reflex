"""Deterministic SSA-dataflow to RV32I lowering with explicit spilling.

Every static definition owns a spill slot outside the task sandbox. Three
physical registers are operation temporaries; x31/x28 hold spill/result bases.
PHI nodes become predecessor-edge parallel copies using scratch slots. This is
conservative allocation, not a claim of optimal register use.
"""
from __future__ import annotations

from pathlib import Path
import json
import random

import numpy as np

from reflex.riscv import (Rv32i, add, addi, and_, beq, bne, jal, lui, lw, or_,
                          pack, slt, sub, sw, xor_)
from ncm.rv32 import sll, srl, sltiu
from ncm.vm import MEM_BASE, MEM_WORDS
from .dataflow import DFProgram, DataflowMachine

SPILL_BASE = 0x6000
RESULT_BASE = 0x7000
DEFAULT_TEMPS = (1, 2, 3)


def spill_slot(ref: int) -> int:
    return -ref - 1 if ref < 0 else 16 + ref


class Assembler:
    def __init__(self):
        self.items = []
        self.labels = set()

    def label(self, name):
        if name in self.labels: raise ValueError(f"duplicate label {name}")
        self.labels.add(name); self.items.append(("label", name))

    def word(self, word): self.items.append(("word", word))
    def branch(self, op, a, b, target): self.items.append((op, a, b, target))
    def jump(self, target): self.items.append(("jal", 0, 0, target))

    def assemble(self):
        positions = {}
        pc = 0
        for item in self.items:
            if item[0] == "label": positions[item[1]] = pc
            else: pc += 4
        words = []
        pc = 0
        for item in self.items:
            if item[0] == "label": continue
            if item[0] == "word": word = item[1]
            elif item[0] in ("bne", "beq"):
                encoder = bne if item[0] == "bne" else beq
                word = encoder(item[1], item[2], positions[item[3]] - pc)
            elif item[0] == "jal": word = jal(item[1], positions[item[3]] - pc)
            else: raise ValueError(item)
            words.append(word); pc += 4
        return words


def lower_program(program: DFProgram, temps=DEFAULT_TEMPS) -> list[int]:
    if len(set(temps)) != 3 or any(not 1 <= r <= 27 for r in temps):
        raise ValueError("need three distinct non-base physical temporaries")
    a, b, c = temps
    asm = Assembler()
    asm.word(lui(31, SPILL_BASE >> 12)); asm.word(lui(28, RESULT_BASE >> 12))
    by_block = {}
    for index, instruction in enumerate(program.instructions):
        by_block.setdefault(instruction.block, []).append(index)

    def load(ref, register): asm.word(lw(register, 31, 4 * spill_slot(ref)))
    def store(ref, register): asm.word(sw(register, 31, 4 * spill_slot(ref)))

    def edge_copies(pred, succ, edge_name):
        phis = [i for i in by_block[succ] if program.instructions[i].op == "PHI"]
        # Two phases preserve parallel-copy semantics, including PHI cycles.
        for j, index in enumerate(phis):
            incoming = dict(program.instructions[index].incoming)
            if pred not in incoming: raise ValueError(f"missing PHI edge {pred}->{succ}")
            load(incoming[pred], a)
            asm.word(sw(a, 31, 4 * (16 + len(program.instructions) + j)))
        for j, index in enumerate(phis):
            asm.word(lw(a, 31, 4 * (16 + len(program.instructions) + j)))
            store(index, a)

    return_count = 0
    for block, indices in by_block.items():
        asm.label(f"block_{block}")
        for index in indices:
            instruction = program.instructions[index]
            op = instruction.op
            if op == "PHI" and instruction.incoming: continue
            refs = instruction.srcs
            if op == "PHI":
                load(refs[0], a); store(index, a)
            elif op == "CONST":
                asm.word(addi(a, 0, instruction.imm)); store(index, a)
            elif op in ("ADD", "SUB", "AND", "OR", "XOR", "SHL", "SHR", "EQ", "LT"):
                load(refs[0], a); load(refs[1], b)
                encoder = {"ADD": add, "SUB": sub, "AND": and_, "OR": or_, "XOR": xor_,
                           "SHL": sll, "SHR": srl, "LT": slt}.get(op)
                if op == "EQ":
                    asm.word(xor_(a, a, b)); asm.word(sltiu(a, a, 1))
                else: asm.word(encoder(a, a, b))
                store(index, a)
            elif op == "LOAD":
                load(refs[0], a); asm.word(lw(a, a, 0)); store(index, a)
            elif op == "STORE":
                load(refs[0], a); load(refs[1], b); asm.word(sw(b, a, 0))
            elif op == "SELECT":
                load(refs[0], a); load(refs[1], b); load(refs[2], c)
                asm.branch("beq", a, 0, f"select_false_{index}")
                asm.word(add(a, b, 0)); asm.jump(f"select_end_{index}")
                asm.label(f"select_false_{index}"); asm.word(add(a, c, 0))
                asm.label(f"select_end_{index}"); store(index, a)
            elif op == "RETURN":
                load(refs[0], a); asm.word(sw(a, 28, 4 * return_count)); return_count += 1
            elif op == "BRANCH":
                # Exactly one branch terminates each original NCM basic block.
                target_pc = index + instruction.imm
                target_block = program.instructions[target_pc].block
                successor_blocks = sorted(by_block)
                fallthrough = block + 1
                if fallthrough not in by_block: raise ValueError("branch has no fallthrough block")
                load(refs[0], a)
                asm.branch("bne", a, 0, f"edge_{block}_{target_block}")
                edge_copies(block, fallthrough, f"edge_{block}_{fallthrough}")
                asm.jump(f"block_{fallthrough}")
                asm.label(f"edge_{block}_{target_block}")
                edge_copies(block, target_block, f"edge_{block}_{target_block}")
                asm.jump(f"block_{target_block}")
            elif op == "HALT":
                asm.word(jal(0, 0))
            else: raise ValueError(op)
        # Non-branch/non-HALT blocks have one implicit fallthrough edge.
        final = program.instructions[indices[-1]]
        if final.op not in ("BRANCH", "HALT"):
            successor = block + 1
            if successor not in by_block: raise ValueError("missing fallthrough")
            edge_copies(block, successor, f"edge_{block}_{successor}")
            asm.jump(f"block_{successor}")
    if return_count != program.output_count:
        raise ValueError("RETURN count does not match program outputs")
    return asm.assemble()


def run_lowered(program: DFProgram, initial: DataflowMachine, temps=DEFAULT_TEMPS,
                max_instructions=20000) -> DataflowMachine:
    words = lower_program(program, temps)
    cpu = Rv32i(); cpu.load_program(pack(*words))
    cpu.uc.mem_write(MEM_BASE, bytes(initial.memory))
    spill = np.zeros(16 + len(program.instructions) + 32, dtype="<u4")
    for ref, handle in initial.defs.items():
        if ref < 0: spill[spill_slot(ref)] = initial.content(handle)
    cpu.uc.mem_write(SPILL_BASE, spill.tobytes())
    cpu.uc.mem_write(RESULT_BASE, bytes(4 * program.output_count))
    steps = 0
    for _ in range(max_instructions):
        word = cpu.fetch(); cpu.step(); steps += 1
        if word == 0x0000006F: break
    else: raise RuntimeError("lowered program did not halt")
    result = initial.clone()
    result.memory = bytearray(cpu.mem_read(MEM_BASE, MEM_WORDS * 4))
    result.outputs = [int.from_bytes(cpu.mem_read(RESULT_BASE + 4 * i, 4), "little")
                      for i in range(program.output_count)]
    result.halted = True
    result.pc = initial.pc
    return result


def differential(program: DFProgram, initial: DataflowMachine, temps=DEFAULT_TEMPS) -> bool:
    expected = program.run(initial)
    actual = run_lowered(program, initial, temps)
    return (expected.halted and actual.halted and expected.outputs == actual.outputs
            and expected.memory_words() == actual.memory_words())


def select_program() -> DFProgram:
    from .dataflow import DFInstruction
    return DFProgram((
        DFInstruction("CONST", imm=7, block=0, origin_pc=0),
        DFInstruction("CONST", imm=0, block=0, origin_pc=1),
        DFInstruction("SELECT", (1, 0, 1), block=0, origin_pc=2),
        DFInstruction("RETURN", (2,), block=0, origin_pc=3),
        DFInstruction("HALT", block=0, origin_pc=4),
    ), 1, (0,))


def trace_to_program(actions, initial: DataflowMachine) -> DFProgram:
    """Unroll one exact neural trace; resolved branches are intentionally omitted.

    This is same-input trace validation, not reusable control-flow synthesis.
    Static loop programs with unresolved branches use lower_program directly.
    """
    from .dataflow import DFAction, DFInstruction
    machine = initial.clone()
    instructions = []
    created_ref = {}
    for action in actions:
        if action.op == "BRANCH":
            machine.step(action)
            continue
        refs = []
        for handle in (action.src1, action.src2, action.src3):
            if handle < 0: continue
            if handle in created_ref: refs.append(created_ref[handle])
            elif 0 <= handle < 16: refs.append(-handle - 1)
            else: raise ValueError(f"unknown trace handle {handle}")
        # All non-branch operations use their leading operands in ISA order.
        node = DFInstruction(action.op, tuple(refs), action.imm, 0, len(instructions))
        if action.op == "HALT" and any(x.op == "HALT" for x in instructions):
            raise ValueError("multiple HALTs")
        instructions.append(node)
        created = machine.step(action)
        if created is not None: created_ref[created] = len(instructions) - 1
        if action.op == "HALT": break
    if not instructions or instructions[-1].op != "HALT":
        raise ValueError("trace did not halt")
    return DFProgram(tuple(instructions), len(machine.outputs), (0,))


def invalid_load_program() -> DFProgram:
    from .dataflow import DFInstruction
    return DFProgram((DFInstruction("LOAD", (-1,), block=0, origin_pc=0),
                      DFInstruction("HALT", block=0, origin_pc=1)), 0, (0,))


def run_differential_suite(data, out, programs=192):
    from .tasks import load_split
    rng = random.Random(602)
    scenarios = []
    for split in ("val", "test", "ood", "critical"):
        scenarios.extend(load_split(data, split))
    # Include every original and critical held-out composition before random programs.
    selected = [s for s in scenarios if s.ood_group in ("composition", "critical_composition")]
    remaining = [s for s in scenarios if s not in selected]
    rng.shuffle(remaining)
    selected = (selected + remaining)[:programs]
    mismatches = []
    for i, scenario in enumerate(selected):
        temps = tuple(rng.sample(range(1, 28), 3))
        if not differential(scenario.program, scenario.initial_machine(), temps):
            mismatches.append(scenario.scenario_id)
    select = select_program()
    if not differential(select, DataflowMachine([0] * 16, [0] * 64)):
        mismatches.append("synthetic_SELECT")
    error_matches = 0
    invalid = invalid_load_program()
    vm_fault = lowered_fault = False
    try: invalid.run(DataflowMachine([0] * 16, [0] * 64))
    except Exception: vm_fault = True
    try: run_lowered(invalid, DataflowMachine([0] * 16, [0] * 64))
    except Exception: lowered_fault = True
    error_matches = int(vm_fault and lowered_fault)
    result = {"programs": len(selected) + 1, "matched": len(selected) + 1 - len(mismatches),
              "mismatches": mismatches, "heldout_compositions": sum(
                  s.ood_group == "composition" for s in selected),
              "critical_filter_accumulate_store": sum(
                  s.ood_group == "critical_composition" for s in selected),
              "semantics": ["SSA inputs and definitions", "all-spilled physical allocation",
                            "parallel PHI edge copies", "loop-carried state", "uint32 arithmetic",
                            "signed LT", "logical SHR", "EQ expansion", "SELECT", "LOAD/STORE",
                            "RETURN/HALT", "randomized physical temporaries"],
              "invalid_memory_error_behavior_matched": error_matches,
              "internal_spill_base": hex(SPILL_BASE), "result_base": hex(RESULT_BASE),
              "success": not mismatches and bool(error_matches)}
    Path(out).write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="experiments/neural_dataflow_execution/results/data")
    parser.add_argument("--out", default="experiments/neural_dataflow_execution/results/rv32_differential.json")
    parser.add_argument("--programs", type=int, default=192)
    args = parser.parse_args()
    print(json.dumps(run_differential_suite(args.data, args.out, args.programs), indent=2))


if __name__ == "__main__": main()
