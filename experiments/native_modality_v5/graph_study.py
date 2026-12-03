"""Whole-request graph prediction with training-derived output positions and executable-object discovery."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from experiments.native_modality_v4.controller_codec import request_features, numeric_features, hash_index
from . import suite
from .device import World
from .event_abi import A, Op
from .suite_oracle import verify

MODES=("flat_inline","factored_inline","factored_typed")
SEEDS=(42,91,137)
WIDTH,VOCAB,HIDDEN,KEY=5,112,64,32
EMPTY,STOP=0,1

def keys(receipt):
    result=np.zeros((6,KEY),np.float32)
    i=2
    for _ in range(receipt[1]):
        n=receipt[i];row=receipt[i+1:i+1+n];i+=1+n
        if 1<=row[0]<=6:result[row[0]-1]=numeric_features(row[2:9]+row[11:],KEY)
    return result

def language(prompt):
    terms=re.findall(r"\w+|[^\s\w]",prompt.lower())
    words=np.zeros((72,128),np.float32)
    for i,term in enumerate(terms[:72]):
        padded="^"+term+"$"
        for text,w in [(term,2.)]+[(padded[j:j+3],.5) for j in range(len(padded)-2)]:
            words[i,hash_index(text)%128]+=w
        words[i]/=max(1.,np.linalg.norm(words[i]))
    return request_features(prompt),words

def groups(program,factored):
    if not factored:return {(0,0):program}
    result={};pending=None
    for packet in program:
        action=packet[0]
        if action==A.BEGIN:pending=[packet]
        elif action==A.ADD:pending.append(packet)
        elif action==A.SAVE:
            pending.append(packet);result[1,packet[1]]=pending;pending=None
        elif action==A.REGISTER:result.setdefault((2,packet[2]),[]).append(packet)
        else:result.setdefault((3 if action==A.TX_COMMIT else 0,0),[]).append(packet)
    if pending:raise ValueError("unclosed object")
    return result

def labels(program,layout,flat):
    body=groups(program,not flat)
    target=[]
    for group,n in layout:
        items=body.get(tuple(group),[])
        if len(items)>=n:raise ValueError("insufficient output capacity")
        for p in items:
            if len(p)>WIDTH or min(p)<0 or max(p)+2>=VOCAB:raise ValueError(p)
            target.append([int(v)+2 for v in p]+[EMPTY]*(WIDTH-len(p)))
        target.append([STOP]+[EMPTY]*(WIDTH-1))
        target.extend([[-100]*WIDTH]*(n-len(items)-1))
    return np.array(target,np.int64)

def training(mode):
    rows=[];library=suite.reference_library() if mode=="factored_typed" else {}
    for c in suite.cases("train"):
        w=suite.setup(c,library)
        prog=suite.teacher(c,arm="typed" if library else "inline",world=w)
        rows.append((c.prompt,keys(w.step((A.DISCOVER,))),prog))
    for _,prompt,prog in suite.helpers():rows.extend([(prompt,np.zeros((6,KEY),np.float32),prog)]*5)
    maxima={}
    for _,_,prog in rows:
        for group,body in groups(prog,mode!="flat_inline").items():
            maxima[group]=max(len(body),maxima.get(group,0))
    layout=[(g,n+1) for g,n in sorted(maxima.items())]
    features=[(*language(p),b,labels(prog,layout,mode=="flat_inline")) for p,b,prog in rows]
    return layout,[np.stack(x) for x in zip(*features)]

class GraphModel(nn.Module):
    def __init__(self,length):
        super().__init__()
        self.query=nn.Embedding(length,HIDDEN)
        self.sent=nn.Linear(1024,HIDDEN)
        self.term=nn.Linear(128,HIDDEN)
        self.window=nn.Conv1d(HIDDEN,HIDDEN,3,padding=1)
        self.mix=nn.Sequential(nn.Linear(HIDDEN*2,HIDDEN*2),nn.GELU(),nn.Linear(HIDDEN*2,HIDDEN),nn.GELU())
        self.fields=nn.Linear(HIDDEN,WIDTH*VOCAB)
        self.obj=nn.Linear(KEY,HIDDEN)
        self.ptr=nn.Linear(HIDDEN,HIDDEN)
    def forward(self,summary,words,bank):
        tok=self.term(words);tok=tok+self.window(tok.transpose(1,2)).transpose(1,2)
        q=self.query.weight.unsqueeze(0)+self.sent(summary).unsqueeze(1)
        attn=torch.einsum("bpd,btd->bpt",q,tok)/8
        attn=attn.masked_fill(~words.any(-1).unsqueeze(1),-1e4).softmax(-1)
        h=self.mix(torch.cat([q,attn@tok],-1))
        fields=self.fields(h).reshape(*h.shape[:2],WIDTH,VOCAB)
        ptr=torch.einsum("bpd,bsd->bps",self.ptr(h),self.obj(bank))
        return fields,ptr.masked_fill(~bank.any(-1).unsqueeze(1),-1e4)

def fit(folder,mode,seed,device):
    layout,arrays=training(mode)
    x,words,banks,y=[torch.as_tensor(z,device=device) for z in arrays]
    torch.manual_seed(seed)
    length=sum(n for _,n in layout)
    # Match the number of learned positional vectors across representations.
    if length>160:raise ValueError(length)
    model=GraphModel(160).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.001)
    rng=np.random.default_rng(seed)
    if device=="cuda":torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter();count=0
    for step in range(650):
        idx=rng.integers(len(x),size=16);gold=y[idx].clone()
        logits,ptr=model(x[idx],words[idx],banks[idx])
        pointer=(gold[:,:,0]==A.ADD+2)&(gold[:,:,1]==Op.CALL+2)&(gold[:,:,2]>=3)&(gold[:,:,2]<=8)
        opt.zero_grad()
        slot=gold[:,:,2].clone()-3
        gold[:,:,2].masked_fill_(pointer,-100)
        loss=F.cross_entropy(logits[:,:length].reshape(-1,VOCAB),gold.reshape(-1),ignore_index=-100)
        if pointer.any():loss=loss+F.cross_entropy(ptr[:,:length][pointer],slot[pointer])
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        count+=int((gold[:,:,0]!=-100).sum())
    if device=="cuda":torch.cuda.synchronize()
    secs=time.perf_counter()-start
    path=folder/"adapter.safetensors"
    save_file({k:v.cpu().contiguous() for k,v in model.state_dict().items()},str(path))
    meta=dict(mode=mode,seed=seed,layout=layout,updates=650,targets=count,targets_per_s=count/secs,optimization_s=secs,
              trainable=sum(p.numel() for p in model.parameters()),peak_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None)
    (folder/"fit.json").write_text(json.dumps(meta,sort_keys=True)+"\n")
    return model.eval(),meta

@torch.inference_mode()
def emit(model,meta,prompt,w):
    device=next(model.parameters()).device
    summary,words=[torch.as_tensor(x,device=device)[None] for x in language(prompt)]
    bank=torch.zeros(1,6,KEY,device=device)
    def predict():
        fields,ptr=model(summary,words,bank)
        return fields[0].argmax(-1).tolist(),ptr[0].argmax(-1).tolist()
    start=time.perf_counter()
    fields,ptr=predict();passes=1
    packets=[];receipts=[];offset=0
    for _,length in meta["layout"]:
        for i in range(offset,offset+length):
            row=fields[i]
            if row[0]==STOP:break
            packet=[]
            for token in row:
                if token==EMPTY:break
                packet.append(token-2)
            if packet[:2]==[A.ADD,Op.CALL] and len(packet)>=3 and bank.any():packet[2]=ptr[i]+1
            reply=w.step(packet);packets.append(packet);receipts.append(list(reply))
            if packet==[A.DISCOVER] and reply[0]==0 and passes<4:
                bank=torch.as_tensor(keys(reply),device=device)[None];fields,ptr=predict();passes+=1
        offset+=length
    return dict(packets=packets,receipts=receipts,passes=passes,seconds=time.perf_counter()-start)

def trial(model,meta,include_live=True):
    mode=meta["mode"];bank={};checks=[]
    for slot,prompt,teacher in suite.helpers():
        w=World({});g=emit(model,meta,prompt,w);ref=World({});suite.apply(ref,teacher)
        ok=w.dump()==ref.dump()
        if ok:bank[slot]=g["packets"]
        checks.append(dict(slot=slot,accepted=ok,generation=g))
    if mode!="factored_typed":bank={}
    rows=[]
    for case in suite.cases("validation")+suite.cases("test"):
        w=suite.setup(case,bank);g=emit(model,meta,case.prompt,w)
        rows.append(dict(case=case.key,split=case.split,cohort=case.cohort,success=verify(case,w)["success"],
                         generation=g))
    demos=[]
    if include_live:
        for c in suite.cases("demo"):
            demos.append(suite.live(c,lambda prompt,w:emit(model,meta,prompt,w),bank))
    return dict(helpers=checks,rows=rows,demos=demos)

def functional_digest(item):
    if isinstance(item,dict):return {k:functional_digest(v) for k,v in item.items() if k!="seconds"}
    if isinstance(item,list):return [functional_digest(v) for v in item]
    return item

def run(root,device,replay=False):
    for seed in SEEDS:
        for mode in MODES:
            folder=root/f"{mode}-{seed}";folder.mkdir(parents=True,exist_ok=True)
            if replay:
                meta=json.loads((folder/"fit.json").read_text())
                model=GraphModel(160);model.load_state_dict(load_file(str(folder/"adapter.safetensors")));model.eval()
            else:model,meta=fit(folder,mode,seed,device)
            outcome=trial(model,meta)
            path=folder/"records.json.gz"
            if replay:
                with gzip.open(path,"rt") as f:assert functional_digest(outcome)==functional_digest(json.load(f))
            else:
                with gzip.open(path,"wt") as f:json.dump(outcome,f,separators=(",",":"))
            rows=[r for r in outcome["rows"] if r["split"]=="test"]
            print(mode,seed,sum(r["success"] for r in rows),len(rows),sum(r["success"] for r in rows if r["cohort"]=="cross_capability"),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--device",default="cuda")
    p.add_argument("--replay",action="store_true");a=p.parse_args();torch.set_num_threads(1);run(a.out,a.device,a.replay)
