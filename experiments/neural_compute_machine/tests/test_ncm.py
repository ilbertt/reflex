from __future__ import annotations

import numpy as np
import pytest
import torch

from ncm.model import Controller, decode, field_masks
from ncm.observations import make_trace
from ncm.programs import (HELDOUT_COMPOSITIONS, PRIMITIVES, TRAIN_COMPOSITIONS,
                          generate_scenarios, make_scenario)
from ncm.rv32 import differential, run_differential_suite
from ncm.vm import Action, Machine, MEM_BASE, VMFault, s32, u32


def test_arithmetic_signedness_overflow_and_shifts():
    m = Machine([0] * 16)
    program = [Action("CONST", 0, imm=-1), Action("CONST", 1, imm=1),
               Action("ADD", 2, 0, 1), Action("SUB", 3, 2, 1),
               Action("LT", 4, 0, 1), Action("SHR", 5, 0, 1),
               Action("CONST", 6, imm=33), Action("SHL", 7, 1, 6),
               Action("EQ", 8, 0, 0), Action("HALT")]
    m.run(program)
    assert m.regs[2] == 0 and m.regs[3] == 0xFFFFFFFF
    assert m.regs[4] == 1  # -1 < 1, signed
    assert m.regs[5] == 0x7FFFFFFF  # logical, not arithmetic, right shift
    assert m.regs[7] == 2  # count 33 is masked to one
    assert m.regs[8] == 1


def test_memory_branch_clone_and_explicit_halt():
    initial = Machine(); initial.regs[0] = MEM_BASE; initial.regs[1] = 7
    initial.regs[2] = 2; initial.regs[3] = 1
    # Do-while: mem[0] += 7; counter -= 1; branch to ADD.
    program = [Action("LOAD", 4, src1=0), Action("ADD", 4, 4, 1),
               Action("STORE", src1=0, src2=4), Action("SUB", 2, 2, 3),
               Action("BRANCH", src1=2, imm=-4), Action("HALT")]
    a = initial.clone(); b = initial.clone()
    a.run(program); b.run(program)
    assert a.state_dict() == b.state_dict()
    assert a.memory[0] == 14 and a.halted and a.steps == 11


def test_sandbox_rejects_bad_memory_and_bounds():
    m = Machine(); m.regs[0] = MEM_BASE + 2
    with pytest.raises(VMFault): m.step(Action("LOAD", 1, src1=0))
    m = Machine()
    with pytest.raises(VMFault): m.step(Action("BRANCH", src1=0, imm=300))
    m = Machine(); m.regs[0] = 1
    with pytest.raises(VMFault): m.step(Action("BRANCH", src1=0, imm=-1))
    m = Machine(); m.step(Action("HALT"))
    with pytest.raises(VMFault): m.step(Action("HALT"))


def test_reference_families_and_determinism():
    for family in PRIMITIVES + TRAIN_COMPOSITIONS + HELDOUT_COMPOSITIONS:
        group = "composition" if family in HELDOUT_COMPOSITIONS else ""
        a = make_scenario(family, "train", 3, group)
        b = make_scenario(family, "train", 3, group)
        assert a.to_dict() == b.to_dict()
        m = a.initial_machine(); m.run(list(a.program))
        assert a.verify(m)
        trace = make_trace(a, "ncm")
        assert len(trace["targets"]) == a.reference_steps


def test_splits_have_disjoint_heldout_compositions():
    splits = generate_scenarios(train_n=36, val_n=18, test_n=18, ood_per_group=2)
    train_compositions = {s.components for s in splits["train"]}
    for s in splits["ood"]:
        if s.ood_group == "composition":
            assert s.components not in train_compositions


def test_rv32_randomized_differential():
    result = run_differential_suite(random_programs=12)
    assert result["success"] and result["matched"] == 12


def test_field_masks_and_structured_decoding():
    m = Controller("ncm_attention", hidden=32, recurrent=32)
    h = m.initial_state(1)
    values = torch.zeros(1, m.n_values, dtype=torch.int64)
    feedback = torch.zeros(1, 18)
    task = {"components": torch.tensor([[1, 0, 0]]),
            "args": torch.full((1, 3, 4), 32), "outputs": torch.full((1, 3), 32),
            "params": torch.zeros(1, 3, dtype=torch.int64),
            "mask": torch.tensor([[1., 0., 0.]])}
    context = m.encode_task(task)
    h, out = m.step(values, feedback, context, h)
    action = decode(out, "ncm_attention")
    assert isinstance(action, Action)
    ops = torch.tensor([[0, 1, 10, 11, 12, 13]])
    masks = field_masks(ops, "ncm_attention")
    assert masks["const"].tolist() == [[True, False, False, False, False, False]]
    assert masks["branch"].tolist() == [[False, False, False, False, True, False]]
    assert not masks["dst"][0, -1]


def test_execution_not_reference_trace_is_authority():
    # Two different programs with the same architectural result.
    a = Machine(); b = Machine()
    a.run([Action("CONST", 0, imm=2), Action("CONST", 1, imm=3),
           Action("ADD", 2, 0, 1), Action("HALT")])
    b.run([Action("CONST", 2, imm=5), Action("HALT")])
    assert a.regs[2] == b.regs[2] == 5
    assert len(a.state_dict()["regs"]) == len(b.state_dict()["regs"])
