import numpy as np
import torch

from wsp2.data import make_scenarios, trace
from wsp2.evaluate import rollout
from wsp2.fields import encode
from wsp2.machine import RawSandbox
from wsp2.model import construct_programmed
from wsp2.observations import N_OBS, observe


def test_raw_observation_has_no_protocol_phase():
    env = RawSandbox(make_scenarios("train", 1)[0]); x = observe(env)
    assert x.shape == (N_OBS,)
    assert x[54:57].sum() == x[57:60].sum() == 1
    assert x[51] == 0  # raw result, before any syscall


def test_reference_traces_verify_all_outcomes():
    for split in ("train", "val", "test", "ood"):
        for s in make_scenarios(split, 24):
            _, _, env = trace(s); assert env.verify_final()


def test_programmed_raw_recurrent_closed_loop():
    model = construct_programmed()
    for split in ("train", "val", "ood"):
        for s in make_scenarios(split, 12):
            r = rollout(model, s)
            assert r["success"], (s, r)


def test_pc_relocation_does_not_change_programmed_decisions():
    model = construct_programmed(); s = make_scenarios("train", 1)[0]
    s.pc_start = 0x1800; a = rollout(model, s)
    s.pc_start = 0x4800; b = rollout(model, s)
    assert a["success"] and b["success"]
    assert [e.split(":")[0:2] for e in a["events"]] == [e.split(":")[0:2] for e in b["events"]]
