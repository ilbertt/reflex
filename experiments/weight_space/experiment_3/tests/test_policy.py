import numpy as np
import torch

from wsp3.policy import Policy3
from wsp3.train import dagger


def test_zero_residual_exactly_matches_base():
    x=torch.from_numpy(np.random.default_rng(0).random((2,5,70),dtype=np.float32))
    base=Policy3("original");base.eval()
    with torch.no_grad():expected,_=base(x)
    for mode in ("residual","gated"):
        model=Policy3(mode);model.eval()
        with torch.no_grad():actual,_=model(x)
        for a,b in zip(actual,expected):assert torch.equal(a,b),mode
        assert all(not p.requires_grad for p in model.base.parameters())
        assert torch.count_nonzero(model.learned.weight)==0


def test_dagger_collects_model_visited_states_with_expert_labels():
    model=Policy3("residual")
    rows=dagger(model,0,"cpu",n=2)
    assert len(rows)==2 and all(x.shape[1]==70 and len(x)==len(y) for x,y,_ in rows)


def test_extended_full_head_initializes_to_base():
    x=torch.from_numpy(np.random.default_rng(1).random((1,3,70),dtype=np.float32))
    a=Policy3("original");b=Policy3("full");a.eval();b.eval()
    with torch.no_grad():oa,_=a(x);ob,_=b(x)
    for u,v in zip(oa,ob):assert torch.allclose(u,v)
