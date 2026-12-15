"""Boat CPU. Direct request-to-graph student for the freestanding machine."""
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from reflex.graph import _ROLES, lower
from ...native_modality_v17.guest.fit import WIDTH, BINS, features

SEED, STEPS, LIMIT, BATCH = 2201, 1400, 96, 24
OPS, ARG, OFFSET = 26, 40, 8
DILATION = (1, 2, 4, 8)


def canonical(actions):
    """Number blocks by declaration order and producers by lexical position."""
    functions, blocks = {}, {}
    for op,a,*_ in actions:
        if op==22:
            owner = a
            functions[a]=len(functions)
            blocks[owner]={}
        if op==23:
            blocks[owner][a]=len(blocks[owner])
    result=[]
    for op,a,b,c,*_ in actions:
        if op==22:
            owner=a
        if op==23:
            values={}
        r=[op,a,b,c]
        for j,k in enumerate(_ROLES[op],1):
            v=r[j]
            if k=='D':
                values[v]=len(values)
                r[j]=values[v]
            if k in 'SRV':
                r[j]=values[v]
            if k=='L':
                r[j]=blocks[owner][v]
            if k=='F':
                r[j]=functions[v]
        result.append(r)
    return result


def supported(g):
    return (0<len(g)<=LIMIT and all(
        r[0] not in (16,17,19) and not any(r[4:]) and
        all(-OFFSET<=x<ARG-OFFSET for x in r[1:4]) and
        not (r[0] in (22,24) and r[2]>1) for r in g))


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.words=nn.Parameter(torch.zeros(BINS,WIDTH))
        self.pos=nn.Parameter(torch.empty(LIMIT+1,WIDTH))
        self.prev=nn.Parameter(torch.empty(OPS+3*ARG,WIDTH))
        self.condition=nn.Parameter(torch.empty(OPS,WIDTH))
        for p in (self.pos,self.prev,self.condition):
            nn.init.normal_(p,0,.08)
        self.layers=nn.ModuleList(nn.Linear(2*WIDTH,WIDTH) for _ in DILATION)
        self.op=nn.Linear(WIDTH,OPS)
        self.args=nn.Linear(WIDTH,3*ARG)

    def forward(self,x,rows):
        # STOP also marks the beginning of a stream. No future row enters h.
        prefix=F.pad(rows[:,:-1],(0,0,1,0))
        history=self.prev[prefix[:,:,0]]
        for j in range(3):
            history=history+self.prev[OPS+j*ARG+OFFSET+prefix[:,:,1+j]]
        h=x[:,None,:]@self.words+self.pos[:rows.size(1)]+history*.5
        for step,layer in zip(DILATION,self.layers):
            past=F.pad(h,(0,0,step,0))[:,:h.size(1)]
            h=h+F.relu(layer(torch.cat((h,past),-1)))
        field=F.relu(h+self.condition[rows[:,:,0]])
        return self.op(h),self.args(field).unflatten(-1,(3,ARG))


def export(net,scale):
    weights=[scale,net.words,net.pos,net.prev,net.condition]
    for layer in [*net.layers,net.op,net.args]:
        weights.extend([layer.weight,layer.bias])
    return struct.pack('<4sIII',b'R22S',1,WIDTH,LIMIT)+b''.join(
        p.detach().numpy().astype('<f4').tobytes() for p in weights)


def fit(source,out):
    out.mkdir(parents=True,exist_ok=False)
    rows=json.loads(source.read_bytes())
    assert all(r.get('split','train')=='train' and 'hidden' not in r for r in rows)
    tasks=[r for r in rows if supported(r['actions'])]
    assert tasks
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    rng=np.random.default_rng(SEED)
    tasks=[tasks[i] for i in rng.permutation(len(tasks))[:4096]]
    prompts=[]
    data=[]
    for r in tasks:
        choices=r.get('words') or [r['request']]
        assert len(choices) in (1,4) and all(isinstance(t,str) and t for t in choices)
        prompts.append(choices)
        graph=canonical(r['actions'])
        assert all(row[1]<15 for row in graph if _ROLES[row[0]].startswith('D'))
        lower([row+[0,0] for row in graph])
        data.append(graph)
    variants=len(prompts[0])
    assert all(len(q)==variants for q in prompts)
    raw=torch.from_numpy(np.stack([features(s) for group in prompts for s in group]))
    df=(raw>0).sum(0)
    scale=(1+df.float()).rsqrt()*(df>0)
    raw=F.normalize(raw*scale)
    target=torch.zeros((len(tasks),LIMIT+1,4),dtype=torch.long)
    for i,graph in enumerate(data):
        target[i,:len(graph)]=torch.tensor(graph)
    lengths=torch.tensor(list(map(len,data)))
    role=torch.tensor([[i<len(r) and r[i]!='D' and op not in (22,23)
                        for i in range(3)] for op,r in enumerate(_ROLES)])
    # Function parameter kind is chosen for non-root functions.
    role[22,1]=True
    net=Student()
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00035)
    records=[]
    for step in range(1,STEPS+1):
        ids=torch.randint(len(tasks),(BATCH,))
        x=raw[variants*ids+torch.randint(variants,(BATCH,))]
        gold=target[ids]
        valid=torch.arange(LIMIT+1)[None,:]<=lengths[ids,None]
        op,args=net(x,gold)
        opcode=gold[:,:,0]
        mask=role[opcode]
        loss=F.cross_entropy(op[valid],opcode[valid])+F.cross_entropy(
            args[mask],gold[:,:,1:][mask]+OFFSET)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step==1 or step%100==0:
            records.append(dict(step=step,loss=loss.item(),op_hits=int((op.argmax(-1)[valid]==opcode[valid]).sum()),
                        op_total=int(valid.sum()),arg_hits=int((args.argmax(-1)[mask]==gold[:,:,1:][mask]+OFFSET).sum()),
                        arg_total=int(mask.sum())))
    blob=export(net,scale)
    (out/'guest.bin').write_bytes(blob)
    meta=dict(seed=SEED,steps=STEPS,batch=BATCH,train=len(tasks),variants=variants,
              positions=int(lengths.sum()),parameters=sum(p.numel() for p in net.parameters()),
              bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest(),ids=[r['id'] for r in tasks],
              training_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),teacher_forced=records)
    (out/'fit.json').write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n')
    print('student22',len(tasks),variants,meta['sha256'],records[-1])


if __name__=='__main__':
    fit(*map(Path,sys.argv[1:]))
