from pathlib import Path

import numpy as np
import torch

from reflex.riscv import addi, beq, decompose, lui, sub
from weight_space.actions import ACTIONS, assemble
from weight_space.dataset import make_scenarios, trace_scenario
from weight_space.features import N_FEATURES, extract_features
from weight_space.models import StructuredController, construct_programmed
from weight_space.protocol import programming_rules
from weight_space.sandbox import Scenario, SyscallSandbox


def test_action_words_match_reflex_encoders():
    assert assemble("copy_a0_fd") == addi(10, 20, 0)
    assert assemble("advance_buf") != assemble("reduce_len")
    assert len({assemble(i) for i in range(len(ACTIONS))}) == len(ACTIONS)


def test_rv32i_signed_and_modulo_encoding():
    assert decompose(addi(31, 30, -1))[1] == 31
    assert (sub(1, 2, 3) >> 30) & 1
    assert lui(5, 0xFFFFF) == 0xFFFFF2B7
    # Branch immediates retain sign and byte offsets in the B-type encoding.
    assert beq(1, 2, -4) == 0xFE208EE3


def test_programmed_detectors_are_exact():
    model = construct_programmed()
    rules = programming_rules()
    for i, rule in enumerate(rules):
        x = torch.zeros(1, N_FEATURES)
        x[0, rule.pc] = 1
        from weight_space.actions import OPERATIONS
        from weight_space.sandbox import STATUS_INDEX
        x[0, 16 + OPERATIONS.index(rule.op)] = 1
        n = 2
        if rule.status:
            x[0, 20 + STATUS_INDEX[rule.status]] = 1
            n += 1
        with torch.no_grad():
            h = torch.relu(model.input(x))[0, i]
        assert h.item() == 1.0
        x[0, rule.pc] = 0
        with torch.no_grad():
            assert torch.relu(model.input(x))[0, i].item() == 0.0


def test_feature_shape_and_buffer_validity():
    s = make_scenarios("train", 1)[0]
    env = SyscallSandbox(s)
    x = extract_features(env)
    assert x.shape == (N_FEATURES,) and x.dtype == np.float32
    assert x[62] == 1 and x[16:20].sum() == 1


def test_reference_traces_execute_and_verify():
    for split in ("train", "val", "test", "ood"):
        for scenario in make_scenarios(split, 16):
            _, _, env = trace_scenario(scenario)
            assert env.verify_final()


def test_programmed_model_closed_loop_without_rule_dispatch():
    model = construct_programmed()
    for s in make_scenarios("ood", 8):
        env = SyscallSandbox(s)
        for _ in range(32):
            if env.halted:
                break
            x = torch.from_numpy(extract_features(env)[None])
            action = int(model(x).argmax(-1))
            env.execute(action)
        assert env.verify_final(), (s, env.events)
