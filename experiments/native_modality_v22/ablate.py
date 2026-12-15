"""Supplementary isolation of update effects with identical readout and batches."""
from argparse import Namespace
from pathlib import Path
import sys
import torch
from unittest.mock import patch
from . import gpu


def train(root,out):
    base,tok=gpu.backbone(gpu.MODELS['medium'])
    params=Namespace(root=root,out=out,name='no_delta',stage='fit',model='medium',mode='direct',
            rep='R2',semantic=True,split='broad',size=4000,batch=32,seed=22,steps=512,
            random=False,wordings=1)
    out.mkdir()
    original=gpu.attach
    def zero(base):
        original(base)
        for k,w in base.named_parameters():
            if w.requires_grad:
                assert k.endswith(('.left','.right'))
                w.register_hook(torch.zeros_like)
    with patch.object(gpu,'attach',zero):
        gpu.training(base,tok,params)
    state=gpu.load_file(str(out/'adapter.safetensors'))
    right=[w for name,w in state.items() if name.endswith('.right')]
    assert len(right)==8 and all(torch.count_nonzero(w).item()==0 for w in right)
    print('verified zero functional layer updates')


if __name__=='__main__':
    train(*map(Path,sys.argv[1:]))
