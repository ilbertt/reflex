"""Deterministic CPU fit. No inference-time dictionary or source decoder."""
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ...native_modality_v17.guest.fit import WIDTH, BINS, features
from .corpus import bank

SEED, STEPS, LIMIT, BATCH = 2301, 1500, 12, 64
OPS = 48
DILATION = (1, 2, 4)


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.words=nn.Parameter(torch.zeros(BINS,WIDTH))
        self.pos=nn.Parameter(torch.empty(LIMIT+1,WIDTH))
        self.prev=nn.Parameter(torch.empty(OPS,WIDTH))
        for p in (self.pos,self.prev):
            nn.init.normal_(p,0,.08)
        self.layers=nn.ModuleList(nn.Linear(2*WIDTH,WIDTH) for _ in DILATION)
        self.op=nn.Linear(WIDTH,OPS)

    def forward(self,x,tape):
        history=self.prev[F.pad(tape[:,:-1],(1,0))]
        h=x[:,None,:]@self.words+self.pos[:tape.size(1)]+history
        for step,layer in zip(DILATION,self.layers):
            past=F.pad(h,(0,0,step,0))[:,:h.size(1)]
            h=h+F.relu(layer(torch.cat((h,past),-1)))
        return self.op(h)


def export(net,scale):
    weights=[scale,net.words,net.pos,net.prev]
    for layer in [*net.layers,net.op]:
        weights.extend([layer.weight,layer.bias])
    return struct.pack('<4sIII',b'R23S',1,WIDTH,LIMIT)+b''.join(
        p.detach().numpy().astype('<f4').tobytes() for p in weights)


def fit(out):
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    rows=list(bank())
    data=json.dumps(rows,sort_keys=True).encode()+b'\n'
    (out/'train.json').write_bytes(data)
    raw=torch.from_numpy(np.stack([features(r['request']) for r in rows]))
    df=(raw>0).sum(0)
    scale=(1+df.float()).rsqrt()*(df>0)
    raw=F.normalize(raw*scale)
    lengths=torch.tensor([len(r['tape']) for r in rows])
    width=int(lengths.max())+1
    target=torch.zeros(len(rows),width,dtype=torch.long)
    for i,r in enumerate(rows):
        target[i,:len(r['tape'])]=torch.tensor(r['tape'])
    net=Student()
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00035)
    records=[]
    for step in range(1,STEPS+1):
        ids=torch.randint(len(rows),(BATCH,))
        gold=target[ids]
        valid=torch.arange(width)[None,:]<=lengths[ids,None]
        logits=net(raw[ids],gold)
        loss=F.cross_entropy(logits[valid],gold[valid])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step==1 or step%100==0:
            records.append(dict(step=step,loss=loss.item(),norm=norm.item(),
                        hits=int((logits.argmax(-1)[valid]==gold[valid]).sum()),total=int(valid.sum())))
    blob=export(net,scale)
    (out/'guest.bin').write_bytes(blob)
    meta=dict(seed=SEED,steps=STEPS,batch=BATCH,train=len(rows),
              distinct_tapes=len({tuple(r['tape']) for r in rows}),
              positions=int(lengths.sum()),parameters=sum(p.numel() for p in net.parameters()),
              bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest(),
              training_sha256=hashlib.sha256(data).hexdigest(),teacher_forced=records)
    (out/'fit.json').write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n')
    print('student23',len(rows),meta['sha256'],records[-1])


if __name__=='__main__':
    fit(Path(sys.argv[1]))
