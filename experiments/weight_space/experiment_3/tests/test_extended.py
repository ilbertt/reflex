import torch

from wsp2.model import construct_programmed
from wsp3.extended import (ExtendedSandbox, FIELD_OPS, Scenario3, encode9,
                           make_scenarios, observe, reference, trace)


def test_extended_reference_traces_verify():
    for split in ("train","val","test","ood"):
        for s in make_scenarios(split,20):
            _,_,env=trace(s);assert env.verify_final()


def test_extended_observations_and_structured_ops():
    s=make_scenarios("train",1)[0];env=ExtendedSandbox(s);x=observe(env)
    assert x.shape==(70,) and x[54:70].sum()>=2
    assert set(FIELD_OPS)>= {"lw","sw","beq","blt","jal"}


def test_new_capabilities_are_absent_from_exp2_base():
    base=construct_programmed()
    # Old output head has no LW/SW/branch/JAL classes at all.
    assert base.op.out_features==4
    for s in make_scenarios("train",3):
        assert any(f.op in ("lw","sw","beq","blt","jal") for f in reference(s))
