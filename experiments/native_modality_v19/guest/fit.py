"""RunPod-only training for the independent, freestanding graph student."""
import hashlib
import json
import os
from pathlib import Path
import random
import struct
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

from reflex.graph import _ROLES, lower
from ...native_modality_v16.study.oracle import machine
from ...native_modality_v18.guest.fit import features

D, LIMIT, K, SEED = 96, 48, 16, 1901
SAMPLES = [([2,-3,4,0],5), ([], -2), ([3,6,0,-1],1)]
OFF = (0,26,58,90)
# Fallback is rejection for unsupported types. No textual generation.
KINDS = {'R': (1,), 'V': (0,1), 'S': (0,)}


def kind(row, scope):
    op, a, b = row[:3]
    if op == 11:
        return scope[b][0]
    return b if op == 24 else int(op == 1)


def canonical(actions):
    scope = {}
    result = []
    links = []
    for t, row in enumerate(actions):
        op = row[0]
        if op in (16,17):
            raise ValueError('unsupported allocation')
        if op in (22,23):
            scope = {}
        new = row[:]
        for j, role in enumerate(_ROLES[op],1):
            if role in KINDS:
                ref = scope[row[j]]
                new[j] = ref[2]
                candidates = [i for ty,i,_ in scope.values() if ty in KINDS[role]]
                links.append((t,j-1,candidates,ref[1]))
        if _ROLES[op].startswith('D'):
            new[1] = len(scope)
            scope[row[1]] = kind(row,scope), t, new[1]
        if min(new)<0 or max(new)>31 or len(scope)>15:
            raise ValueError('resident encoding')
        result.append(new)
    return result,links


def decode(logits, attention):
    rows = []
    scope = {}
    for i, prediction in enumerate(logits):
        op = prediction[0]
        if not op:
            return rows
        if i==LIMIT:
            break
        if op in (22,23):
            scope = {}
        row = [op,0,0,0,0,0]
        for j,role in enumerate(_ROLES[op],1):
            if role=='D':
                row[j]=len(scope)
            elif role in KINDS:
                ids=[a for a,(ty,t,_) in scope.items() if ty in KINDS[role]]
                if not ids:
                    return []
                row[j]=max(ids,key=lambda a:attention[i][j-1][scope[a][1]])
            else:
                row[j]=prediction[j]
        if _ROLES[op].startswith('D'):
            scope[row[1]]=kind(row,scope),i,row[1]
        rows.append(row)
    return []


def effects(actions,run):
    values=[]
    try:
        rows=lower(actions)
    except ValueError:
        return None
    for x,s in SAMPLES:
        rc,y,ns,after,fuel=run(rows,x,s)
        if rc or after!=x or fuel>4096:
            return None
        values.extend((y,ns))
    return values


def changes(rows):
    # A bounded, task-independent confusion model. The checked executor
    # discards changes with no observed semantic difference.
    scope=[]
    for i,r in enumerate(rows):
        if r[0] in (22,23):
            scope=[]
        if r[0] in (6,7,8,9,10):
            for op in (6,7,8,9,10):
                if op!=r[0]:
                    yield i,0,op
        if r[0] == 5:
            yield i,2,(r[2]+1)%32
        for j,role in enumerate(_ROLES[r[0]],1):
            if role in KINDS:
                for a in scope:
                    if a!=r[j]:
                        yield i,j,a
        if _ROLES[r[0]].startswith('D'):
            scope.append(r[1])


def trajectories(gold,snapshots,run):
    rng=random.Random(SEED)
    for i,rows in enumerate(gold):
        wanted=effects(rows,run)
        if wanted is None:
            continue
        def emit(bad,t,j,origin):
            observed=effects(bad,run)
            if observed is not None and observed!=wanted:
                yield dict(index=i,source=origin,bad=bad,observed=observed,expected=wanted,
                           command=[29 if j else 27,t,j,rows[t][j]] if j else [27,t,0,*rows[t]])
        for step,attempts in snapshots.items():
            bad=attempts[i]
            if len(bad)!=len(rows):
                continue
            delta=[(t,j) for t,row in enumerate(rows) for j in range(4) if row[j]!=bad[t][j]]
            if len(delta)==1:
                yield from emit(bad,*delta[0],'prediction_'+str(step))
        edits=list(changes(rows))
        rng.shuffle(edits)
        for t,j,v in edits[:16]:
            bad=[row[:] for row in rows]
            bad[t][j]=v
            yield from emit(bad,t,j,'mutation')


def fit_edits(z,records):
    """Learn a score over single numerical row/field replacements."""
    examples=[]
    for r in records:
        _,t,j,v,*_=r['command']
        features=[min(1.,max(-1.,x/16)) for x in r['observed']+r['expected']]
        examples.append((r['index'],t,OFF[j]+v,features))
    ids,sites,target,numbers=[torch.tensor(x,device='cuda') for x in zip(*examples)]
    raw=torch.zeros(len(records),LIMIT,4,dtype=torch.long)
    lengths=[]
    for i,r in enumerate(records):
        lengths.append(len(r['bad']))
        raw[i,:lengths[-1]]=torch.tensor([a[:4] for a in r['bad']])
    raw=raw.cuda()
    mask=torch.arange(LIMIT,device='cuda')[None,:]<torch.tensor(lengths,device='cuda')[:,None]
    offset=torch.tensor(OFF,device='cuda')
    categorical=F.one_hot(raw+offset,122).sum(-2).float()
    a=nn.Linear(D+122+12,D).cuda()
    b=nn.Linear(D,123).cuda()
    params=[a.weight,a.bias,b.weight,b.bias]
    opt=torch.optim.AdamW(params,lr=.004)
    history=[]
    for step in range(450):
        ix=torch.randint(len(records),(64,),device='cuda')
        features=torch.cat((z[ids[ix],:LIMIT]/8,categorical[ix],
                            numbers[ix,None,:].expand(-1,LIMIT,-1)),dim=-1)
        result=b(F.relu(a(features)))
        pos=result[...,0].masked_fill(~mask[ix],-1e9)
        value=result[torch.arange(len(ix),device='cuda'),sites[ix],1:]
        loss=F.cross_entropy(pos,sites[ix])+F.cross_entropy(value,target[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (0,149,299,449):
            history.append([step+1,float(loss.detach())])
    return params,history


def fit(path,out):
    out.mkdir(parents=True,exist_ok=True)
    records=[r for r in json.loads(path.read_bytes()) if r['split']=='train']
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    accepted=[]
    gold=[]
    links=[]
    for r in records:
        if len(r['actions'])>LIMIT:
            continue
        try:
            rows,refs=canonical(r['actions'])
        except ValueError:
            continue
        links.extend((len(gold),*link) for link in refs)
        accepted.append(r)
        gold.append(rows)
    assert accepted and links
    x=torch.tensor([features(r['request']) for r in accepted],device='cuda')
    scale=((x>0).sum(0)+1).float().rsqrt()*(x.sum(0)>0)
    x=F.normalize(x*scale)
    words=nn.Parameter(torch.zeros(1024,D,device='cuda'))
    position=nn.Parameter(torch.randn(LIMIT+1,D,device='cuda')*.35)
    layer=nn.Linear(D,D).cuda()
    head=nn.Linear(D,122).cuda()
    query=nn.Linear(D,K*3).cuda()
    keys=nn.Parameter(torch.randn(LIMIT+1,K,device='cuda')*.1)
    tags=nn.Parameter(torch.randn(26,K,device='cuda')*.1)
    params=[words,position,layer.weight,layer.bias,head.weight,head.bias,
            query.weight,query.bias,keys,tags]
    y=torch.full((len(gold),LIMIT+1,4),-100,dtype=torch.long)
    for i,rows in enumerate(gold):
        for t,row in enumerate(rows):
            y[i,t,0]=row[0]
            for j,role in enumerate(_ROLES[row[0]],1):
                if role not in KINDS and role!='D':
                    y[i,t,j]=row[j]
        y[i,len(rows),0]=0
    y=y.cuda()
    ii,tt,jj,ptr=[torch.tensor(a,device='cuda') for a in zip(*[(i,t,j,p) for i,t,j,_,p in links])]
    accessible=torch.zeros(len(links),LIMIT+1,dtype=torch.bool)
    for n,(_,_,_,indices,_) in enumerate(links):
        accessible[n,indices]=True
    accessible=accessible.cuda()
    opt=torch.optim.AdamW(params,lr=.009)
    history=[]
    snapshots={}
    start=time.perf_counter()
    for step in range(1,1201):
        if step in (601,1001):
            opt.param_groups[0]['lr']*=.35
        q=F.dropout(x,p=.04 if step<150 else 0.)@words
        z=F.relu(layer(F.relu(position[None]+q[:,None])))
        logits=head(z).split((26,32,32,32),dim=-1)
        queries=query(z).view(len(gold),LIMIT+1,3,K)
        producer=keys[None]+tags[y[...,0].clamp_min(0)]
        binding=(queries[ii,tt,jj,None,:]*producer[ii]).sum(-1).masked_fill(~accessible,-1e9)
        ce=[F.cross_entropy(h.flatten(0,1),y[...,j].flatten(),ignore_index=-100)
            for j,h in enumerate(logits)]
        loss=sum(ce)+F.cross_entropy(binding,ptr)
        if step in (1,150,240,350,500,700,900,1200):
            pred=torch.stack([h.argmax(-1) for h in logits],-1)
            correct=((pred==y)|(y==-100)).all(-1).all(-1)
            missed=torch.zeros(len(gold),device='cuda').scatter_add_(
                0,ii,(binding.argmax(-1)!=ptr).float())
            count=int((correct&(missed==0)).sum())
            history.append([step,float(loss.detach()),count,len(gold)])
            print('guest',history[-1],flush=True)
            with torch.no_grad():
                actual=keys[None]+tags[pred[...,0]]
                attention=torch.einsum('btjk,bpk->btjp',queries,actual)
                snapshots[step]=[decode(p,a) for p,a in zip(pred.tolist(),attention.tolist())]
            if step>=500 and count==len(gold) and loss.detach()<.001:
                break
        if step!=1200:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.)
            opt.step()
    run=machine(Path(os.environ.get('REFLEX_V19_VM','/root/machine.so')))
    training=list(trajectories(gold,snapshots,run))
    repair,repair_loss=fit_edits(z.detach(),training)
    params.extend(repair)
    torch.cuda.synchronize()
    dest=out/'guest.bin'
    with dest.open('wb') as f:
        f.write(struct.pack('<4sIII',b'R19S',1,D,LIMIT))
        for tensor in [scale,*params]:
            assert torch.isfinite(tensor).all()
            f.write(tensor.detach().cpu().numpy().astype('<f4').tobytes())
    stats=dict(seed=SEED,history=history,train=len(records),seconds=time.perf_counter()-start,
               included=[r['id'] for r in accepted],parameters=sum(t.numel() for t in params),
               training_exact=sum(a==b for a,b in zip(gold,snapshots[step])),
               corrections=len(training),real=sum(r['source']!='mutation' for r in training),
               correction_loss=repair_loss,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
               corpus_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               protocol_sha256=hashlib.sha256(Path(__file__).with_name('panel.json').read_bytes()).hexdigest())
    (out/'fit.json').write_text(json.dumps(stats,indent=2,sort_keys=True)+'\n')
    (out/'corrections.json').write_text(json.dumps(training,separators=(',',':'))+'\n')
    print('guest seal',stats['training_exact'],stats['real'],stats['sha256'],flush=True)


if __name__=='__main__':
    fit(*map(Path,sys.argv[1:]))
