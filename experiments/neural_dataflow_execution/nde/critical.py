"""Held-out filter/accumulate/store compositions using only known primitives."""
from __future__ import annotations

import hashlib

import numpy as np

from ncm.programs import Builder, Scenario
from ncm.vm import Action, Machine, MEM_BASE, MEM_WORDS, N_REGS, s32, u32


def make_critical(index: int) -> Scenario:
    identity = f"ood:critical_composition:count_lt+array_sum+copy:{index}"
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "little"))
    components = ("count_lt", "array_sum", "copy")
    while True:
        slots = rng.permutation(N_REGS).tolist()
        args = (tuple(slots[0:3]), tuple(slots[3:5]), tuple(slots[5:8]))
        outputs = tuple(slots[8:11])
        if (sum(sum(x) for x in args) + sum(outputs)) % 2 == 0: break
    pointer_slot, length_slot, threshold_slot = args[0]
    destination_slot = args[2][1]
    count_out, sum_out, length_out = outputs
    used = set(slots[:11])
    scratch = [x for x in slots[11:]] + [args[2][0]]
    i, one, four, current, predicate, value = scratch[:6]
    length = int(rng.integers(3, 9))
    source_index = int(rng.integers(0, 12))
    destination_index = int(rng.integers(24, 48))
    pointer = MEM_BASE + 4 * source_index
    destination = MEM_BASE + 4 * destination_index
    threshold = int(rng.integers(-3, 12))
    regs = np.asarray([int(x) for x in rng.integers(0, 32, N_REGS)], dtype=np.uint32)
    memory = np.asarray([int(x) for x in rng.integers(0, 32, MEM_WORDS)], dtype=np.uint32)
    array = np.asarray([u32(x) for x in rng.integers(-12, 24, length)], dtype=np.uint32)
    memory[source_index:source_index + length] = array
    for slot, content in zip(args[0], (pointer, length, threshold)): regs[slot] = u32(content)
    for slot, content in zip(args[1], (pointer, length)): regs[slot] = u32(content)
    for slot, content in zip(args[2], (pointer, destination, length)): regs[slot] = u32(content)

    b = Builder()
    b.emit("CONST", sum_out, imm=0); b.emit("CONST", count_out, imm=0)
    b.emit("CONST", i, imm=0); b.emit("CONST", one, imm=1); b.emit("CONST", four, imm=4)
    b.emit("CONST", length_out, imm=0); b.emit("ADD", length_out, length_slot, length_out)
    b.emit("ADD", current, pointer_slot, four); b.emit("SUB", current, current, four)
    b.label("loop"); b.emit("LT", predicate, i, length_slot)
    b.branch(predicate, "body"); b.branch(one, "end")
    b.label("body"); b.emit("LOAD", value, src1=current)
    b.emit("LT", predicate, value, threshold_slot)
    b.branch(predicate, "accepted"); b.branch(one, "next")
    b.label("accepted"); b.emit("ADD", sum_out, sum_out, value)
    b.emit("ADD", count_out, count_out, one)
    b.label("next"); b.emit("ADD", current, current, four)
    b.emit("ADD", i, i, one); b.branch(one, "loop")
    b.label("end"); b.emit("STORE", src1=destination_slot, src2=sum_out); b.emit("HALT")
    program = tuple(b.finish())

    expected_memory = memory.copy()
    selected = [int(x) for x in array if s32(x) < threshold]
    expected_memory[destination_index] = u32(sum(selected))
    expected = {count_out: len(selected), sum_out: u32(sum(selected)), length_out: length}
    machine = Machine(regs, memory); machine.run(list(program))
    scenario = Scenario(identity, "ood", "critical_composition", components, args, outputs,
                        (0, 0, 0), tuple(int(x) for x in regs), tuple(int(x) for x in memory),
                        program, expected, tuple(int(x) for x in expected_memory), machine.steps,
                        "critical-" + "-".join(map(str, slots[:11])))
    if not scenario.verify(machine): raise AssertionError(identity)
    return scenario
