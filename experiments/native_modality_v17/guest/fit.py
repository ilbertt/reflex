"""Supervised task-only numerical student. Fit and export on RunPod."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

WIDTH, LIMIT, SEED, STEPS = 96, 40, 1701, 600
TOKENS = 22  # zero is STOP
NARG = 80    # values -16..63, including signed immediates
BINS = 4096


def index(data):
    h = 2166136261
    for byte in data:
        h = ((h ^ byte) * 16777619) & 0xffffffff
    return (h ^ (h >> 16)) % BINS


def features(prompt):
    """Signed-independent ASCII unigrams, bigrams and character 3/4-grams."""
    bag = np.zeros(BINS, dtype=np.float32)
    words = re.findall(rb'[a-z0-9]+', prompt.encode('utf-8').lower())
    prev = None
    for word in words:
        bag[index(b'W'+word)] += 4
        if prev is not None:
            bag[index(b'B'+prev+b' '+word)] += 1
        prev = word
        chars = b'^'+word+b'$'
        for n in (3,4):
            for i in range(len(chars)-n+1):
                bag[index(b'C'+chars[i:i+n])] += 1
    return bag


def legal(op, field):
    if op in (1,3,4,13,17):return [(0,15),(0,0),(0,0)][field]
    if op in (2,11):return [(0,15),(0,15),(0,0)][field]
    if op == 5:return [(0,15),(-16,63),(0,0)][field]
    if op == 12:return [(0,15),(0,LIMIT-1),(0,15)][field]
    if op == 14:return [(0,LIMIT-1),(0,0),(0,0)][field]
    if op == 15:return [(0,15),(0,LIMIT-1),(0,0)][field]
    if op == 16:return [(0,15),(0,15),(1,2)][field]
    return (0,15)


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Parameter(torch.zeros(BINS,WIDTH))
        self.pos = nn.Parameter(torch.empty(LIMIT+1,WIDTH))
        self.prefix = nn.Parameter(torch.empty(TOKENS+3*NARG,WIDTH))
        self.condition = nn.Parameter(torch.empty(TOKENS,WIDTH))
        for p in (self.pos,self.prefix,self.condition):
            nn.init.normal_(p,0,0.18)
        self.layer = nn.Linear(WIDTH,WIDTH)
        self.op = nn.Linear(WIDTH,TOKENS)
        self.args = nn.Linear(WIDTH,3*NARG)

    def state(self,prompt,position,prev):
        v = self.pos[position] + prompt
        v = v + 0.5 * (self.prefix[prev[:,0]] +
                       self.prefix[TOKENS+prev[:,1]+16] +
                       self.prefix[TOKENS+NARG+prev[:,2]+16] +
                       self.prefix[TOKENS+2*NARG+prev[:,3]+16])
        return self.layer(F.relu(v))

    def fields(self,h,op):
        return self.args(F.relu(h+self.condition[op])).reshape(-1,3,NARG)


def train(model,train_pairs,device):
    raw = np.stack([features(r['prompt']) for r in train_pairs])
    # Zero unseen weights. Training document frequency alone sets the scale.
    df = (raw > 0).sum(axis=0)
    scales = np.where(df>0, 1/np.sqrt(1+df), 0).astype(np.float32)
    x = torch.tensor(raw * scales,device=device)
    x = F.normalize(x)
    examples=[]
    for i,r in enumerate(train_pairs):
        rows=r['rows']
        assert 0<len(rows)<=LIMIT
        for row in rows:
            assert len(row)==4 and 0<row[0]<TOKENS
            for j,a in enumerate(row[1:]):
                low,high=legal(row[0],j)
                assert low<=a<=high, (r['id'],row)
        examples.extend((i,t,rows[t-1] if t else [0]*4,row)
                        for t,row in enumerate(rows+[[0]*4]))
    idx,pos,prev,target=(torch.tensor(v,dtype=torch.long,device=device)
                         for v in zip(*examples))
    opt=torch.optim.AdamW(model.parameters(),lr=.025,weight_decay=.01)
    log=[]
    base=model.pos.detach().clone()
    live=(target[:,0]!=0).float()
    for step in range(1,STEPS+1):
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group['lr']=.025 if step<=350 else .006 if step<=520 else .002
        # Perturb prompt fragments, retaining the same vectors across each sequence.
        bag=F.dropout(x,p=.20 if step<=500 else 0.,training=True)
        embedded=bag@model.words
        h=model.state(embedded[idx],pos,prev)
        logits=model.op(F.relu(h))
        fields=model.fields(h,target[:,0])
        op_loss=F.cross_entropy(logits,target[:,0])
        arg_loss=F.cross_entropy(fields.transpose(1,2),target[:,1:]+16,reduction='none')
        loss=op_loss+((arg_loss*live[:,None]).sum()/live.sum())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        if step in (1,100,300,500,600):
            exact=(logits.argmax(-1)==target[:,0]) & (
                ((fields.argmax(-1)-16)==target[:,1:]).all(1) | (live==0))
            log.append(dict(step=step,loss=float(loss.detach()),teacher_row_correct=int(exact.sum()),
                            n=len(examples)))
    assert not torch.equal(base,model.pos) and log[-1]['loss']<log[0]['loss']
    return scales,log


@torch.no_grad()
def decode(model,scales,pairs,device):
    bags=np.stack([features(r['prompt']) for r in pairs])
    scores = F.normalize(torch.tensor(bags*scales,device=device))@model.words
    prev=torch.zeros(len(pairs),4,dtype=torch.long,device=device)
    mask=np.full((TOKENS,3,NARG),-np.inf,dtype=np.float32)
    for op in range(TOKENS):
        for j in range(3):
            a,b=legal(op,j)
            mask[op,j,16+a:17+b]=0.
    mask=torch.tensor(mask,device=device)
    outputs=[]
    for step in range(LIMIT+1):
        h=model.state(scores,step,prev)
        op=model.op(F.relu(h)).argmax(-1)
        args=(model.fields(h,op)+mask[op]).argmax(-1)-16
        prev=torch.cat((op[:,None],args),1)
        outputs.append(prev)
    generated=torch.stack(outputs,1).cpu().tolist()
    result=[]
    for pair,stream in zip(pairs,generated):
        stop=next((i for i,row in enumerate(stream) if row[0]==0),None)
        rows=stream[:LIMIT if stop is None else stop]
        result.append(dict(id=pair['id'],split=pair['split'],rows=rows,stop=stop,
                           exact=stop is not None and rows==pair['rows']))
    return result


def dump(path,scales,model):
    # Entire inference image consists of magic/version, dimensions and fp32 parameters.
    tensors=[model.words,model.pos,model.prefix,model.condition,model.layer.weight,
             model.layer.bias,model.op.weight,model.op.bias,model.args.weight,model.args.bias]
    with path.open('wb') as f:
        f.write(struct.pack('<4sIII',b'R17S',1,WIDTH,LIMIT))
        for a in [scales]+[p.detach().cpu().numpy() for p in tensors]:
            assert np.isfinite(a).all()
            f.write(np.asarray(a,dtype='<f4',order='C').tobytes())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(pairs_path,out,device='cuda'):
    out.mkdir(exist_ok=True,parents=True)
    records=json.loads(pairs_path.read_text())
    train_pairs=[r for r in records if r['split']=='train']
    assert len({r['id'] for r in records})==len(records) and train_pairs
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    model=Student().to(device)
    started=time.perf_counter()
    scales,log=train(model,train_pairs,device)
    if device=='cuda':torch.cuda.synchronize()
    duration=time.perf_counter()-started
    model.eval()
    sha=dump(out/'guest.bin',scales,model)
    predictions=decode(model,scales,records,device)
    summary={}
    for split in sorted(set(r['split'] for r in records)):
        rows=[r for r in predictions if r['split']==split]
        summary[split]=dict(n=len(rows),exact=sum(r['exact'] for r in rows),
                            stopped=sum(r['stop'] is not None for r in rows))
    stats=dict(seed=SEED,steps=STEPS,seconds=duration,samples_per_second=len(train_pairs)*STEPS/duration,
               torch=torch.__version__,cuda=torch.version.cuda,device=device,
               peak_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,
               parameters=sum(p.numel() for p in model.parameters()),decoder='task-only MLP',
               train_progress=log,split=summary,sha256=sha,output_rows_max=LIMIT)
    for name,value in [('fit',stats),('predictions',predictions)]:
        (out/(name+'.json')).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(stats),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pairs',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=p.parse_args()
    run(a.pairs,a.out,a.device)
