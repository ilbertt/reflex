"""Additional diagnostics using locked host outputs. No training or search."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch
from .gpu import backbone,MODELS,read,restore,free
from .model import prefix,pad,emit
from ..native_modality_v17.train.run import save
from . import model


def run(root,public):
    base,tok=backbone(MODELS['medium'])
    data=read(public)
    assert all(set(r)=={'id','words'} for r in data)
    drafts=read(root/'predictions/direct22/w2.json')
    net=restore(base,root/'full/spec')
    result={}
    for n in range(0,len(data),12):
        batch=data[n:n+12]
        outputs=emit(net,pad(prefix(base,tok,['typed relation']*len(batch))),
                spec=torch.tensor([drafts[r['id']]['intent'] for r in batch],device='cuda'))
        result.update({r['id']:c for r,c in zip(batch,outputs,strict=True)})
    save(root/'privileged/predicted-spec.json',result)
    model.detach(base)
    net=restore(base,root/'full/direct22')
    def unmasked(previous):
        return torch.ones((len(previous),26),device=previous.device,dtype=torch.bool)
    with patch.object(model,'allowed',unmasked):
        rows=[dict(id=r['id'],request=r['words'][2]) for r in data]
        save(root/'privileged/without-order-mask.json',free(net,base,tok,rows))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
