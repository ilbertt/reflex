"""Secondary missing-predicate study on the frozen v4 storage regression."""
import argparse
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from experiments.native_modality_v4 import corpus, storage as vm
from experiments.native_modality_v4.controller_codec import request_features, numeric_features

ATTRS=("content","group","type","id","version")
TYPES=(vm.BYTES,vm.STR,vm.STR,vm.INT,vm.INT)
KEYS=("identical bytes","same document group","same file type")
KEY_ALIASES=("identical content","same series","same kind")
ORDERS=("earlier arrival","later arrival","higher revision")
ORDER_ALIASES=("first arrival","last arrival","newest version")
LIMIT=64
N_BANK=len(ATTRS)
SEEDS=(42,91,137)

@dataclass(frozen=True)
class Example:
    case: corpus.Case
    key: int
    order: int
    match: int
    other: int

def data(split):
    if split=="duplicate":
        return [Example(c,0,0,5,4) for c in corpus.cases("test") if c.law=="duplicates"]
    rows=[]
    for key in range(3):
        for order in range(3):
            if (key,order)==(0,0):continue
            for i in range(16 if split=="train" else 2):
                k=KEYS[key] if i%2 else KEY_ALIASES[key]
                o=ORDERS[order] if i%3 else ORDER_ALIASES[order]
                hit,miss=((5,4),(3,2))[(i//2)%2]
                match,other=[corpus.STRINGS[x-1] for x in (hit,miss)]
                prompt=(f"Find files with {k}. If another copy has an {o}, file this one in {match}. Keep the rest in {other}."
                        if i%2 else f"Keep the {o} of files with {k} in {other}. Put the remaining matches in {match}.")
                # The second phrasing names the winner; for newer-version/later-arrival, a record
                # with a higher/later peer loses. Ties remain in the winner folder.
                tag=f"relational.{split}.{key}.{order}.{i}"
                seed=int.from_bytes(hashlib.sha256(tag.encode()).digest()[:5],"big")
                rows.append(Example(corpus.Case(tag,prompt,"",split,seed,split!="train"),key,order,hit,miss))
    return rows

def slots(ex):
    order=list(range(1,N_BANK+1));random.Random(ex.case.seed ^ 14571).shuffle(order)
    return order

def accessor(i):
    return (vm.CONTENT,) if i==0 else (vm.META,(0,vm.GROUP,vm.EXT,vm.ID,vm.VERSION)[i])

def helpers():
    return [corpus.block(i+1,TYPES[i],[(vm.ARG,),accessor(i)]) for i in range(N_BANK)]

def world(ex,bank):
    source,_=corpus.layout(ex.case)
    s=vm.Storage(source,strings=corpus.STRINGS)
    for k,code in bank.items():
        relocated=[(vm.SAVE,slots(ex)[int(k)],0) if p[0]==vm.SAVE else tuple(p) for p in code]
        corpus.checked(s,relocated)
    return s

def code(ex,memory):
    handles=slots(ex)
    def prop(i):return (vm.CALL,handles[i]) if memory else accessor(i)
    order_attr=4 if ex.order==2 else 3
    a,b=(vm.PEER,vm.ARG) if ex.order==0 else (vm.ARG,vm.PEER)
    predicate=[(vm.ARG,),prop(ex.key),(vm.PEER,),prop(ex.key),(vm.EQ,),(a,),prop(order_attr),(b,),prop(order_attr),(vm.LT,),(vm.AND,)]
    def place(where):return [(vm.ARG,),(vm.ROOT,),(vm.CONST_STR,where),(vm.CHILD_DIR,),(vm.MOVE,)]
    test=[(vm.ARG,),(vm.ANY,13)]
    chooser=test+[(vm.IF_FALSE_SKIP,5)]+place(ex.match)+test+[(vm.NOT,),(vm.IF_FALSE_SKIP,5)]+place(ex.other)
    return ([(vm.OBJECTS,)] if memory else [])+corpus.block(13,vm.BOOL,predicate)+corpus.block(14,vm.VOID,chooser)+corpus.block(16,vm.VOID,[(vm.EACH_FILE,14)])+[(vm.ACTIVATE,16,1)]

def judge(ex,s):
    if ex.case.law=="duplicates":
        out=corpus.verify(ex.case,s)
        return bool(out["success"])
    files,arr=corpus.layout(ex.case)
    env=vm.Storage.load(s.dump())
    field=ATTRS[ex.key]
    for stage in range(3):
        if stage:
            if env.arrive(arr[stage-1])[0]!=vm.OK:return False
            files=files+[arr[stage-1]]
        snapshot={n["original"]:n for n in env.snapshot() if n["kind"]=="file"}
        if len(files)!=len(snapshot):return False
        for i,f in enumerate(files):
            peers=[j for j,h in enumerate(files) if j!=i and h[field]==f[field]]
            hit=any(j<i if ex.order==0 else j>i if ex.order==1 else files[j]["version"]>f["version"] for j in peers)
            actual=snapshot.get(f["name"],{})
            path="/"+corpus.STRINGS[(ex.match if hit else ex.other)-1]+"/"+f["name"]
            if actual.get("path")!=path or actual.get("content")!=f["content"]:return False
    return env.events-s.events==2

def bank_table(r):
    table=np.zeros((N_BANK,32),np.float32);i=2
    for _ in range(r[1]):
        slot,rev,inp,out,count,n=r[i:i+6];i+=6
        if slot<=N_BANK:table[slot-1]=numeric_features((inp,out,count,*r[i:i+n]),32)
        i+=n
    return table

def encode(actions):
    targets=np.full((LIMIT,3),-100,np.int64)
    for i,p in enumerate(actions):
        targets[i]=tuple(int(v)+2 for v in p)+(0,)*(3-len(p))
    targets[len(actions)]=(1,0,0)
    return targets

class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.prompt=nn.Linear(1024,96)
        self.pos=nn.Embedding(LIMIT,96)
        self.hidden=nn.Sequential(nn.Linear(96,128),nn.GELU(),nn.Linear(128,96),nn.GELU())
        self.ordinary=nn.Linear(96,96)
        self.query=nn.Linear(96,32)
        self.key=nn.Linear(32,32)
    def forward(self,prompt,objects):
        h=self.hidden(self.prompt(prompt)[:,None,:]+self.pos.weight[None,:,:])
        ptr=torch.einsum("btq,bsq->bts",self.query(h),self.key(objects)).masked_fill(~objects.any(-1)[:,None,:],-1e4)
        return self.ordinary(h).reshape(-1,LIMIT,3,32),ptr

def fit(rows,seed,steps,device,path):
    torch.manual_seed(seed)
    model=Predictor().to(device);opt=torch.optim.AdamW(model.parameters(),lr=.004)
    x,bank,target=(torch.as_tensor(np.stack(a),device=device) for a in zip(*rows))
    rng=np.random.default_rng(seed)
    tic=time.perf_counter();positions=0
    if device=="cuda":torch.cuda.reset_peak_memory_stats()
    for _ in range(steps):
        idx=rng.integers(len(rows),size=24); y=target[idx]
        logits,ptr=model(x[idx],bank[idx]);labels=y.clone()
        use=(y[:,:,0]==vm.APPEND+2)&(y[:,:,1]==vm.CALL+2)&(y[:,:,2]>2)&(y[:,:,2]<=N_BANK+2)
        labels[:,:,2].masked_fill_(use,-100)
        loss=F.cross_entropy(logits.reshape(-1,32),labels.reshape(-1),ignore_index=-100)
        if use.any():loss=loss+F.cross_entropy(ptr[use],y[:,:,2][use]-3)
        opt.zero_grad();loss.backward();opt.step()
        positions+=int((y[:,:,0]!=-100).sum())
    if device=="cuda":torch.cuda.synchronize()
    elapsed=time.perf_counter()-tic
    save_file({k:v.cpu().contiguous() for k,v in model.state_dict().items()},str(path))
    return model.eval(),dict(steps=steps,seconds=elapsed,targets=positions,targets_per_second=positions/elapsed,
                             peak_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None)

@torch.inference_mode()
def emit(model,prompt,s):
    device=next(model.parameters()).device
    x=torch.tensor(request_features(prompt),device=device)[None,:]
    bank=torch.zeros(1,N_BANK,32,device=device)
    def predict():
        logits,ptr=model(x,bank)
        return logits[0].argmax(-1).tolist(),ptr[0].argmax(-1).tolist()
    vals,ptr=predict();packets=[];receipts=[];passes=1
    for i in range(LIMIT):
        # Re-read the current prediction after an emitted discovery.
        words=vals[i]
        if words[0]==1:break
        p=[]
        for w in words:
            if w==0:break
            p.append(w-2)
        if p[:2]==[vm.APPEND,vm.CALL] and bool(bank.any()):p=[*p[:2],ptr[i]+1]
        r=s.step(p);packets.append(p);receipts.append(list(r))
        if p==[vm.OBJECTS] and r[0]==vm.OK:
            bank=torch.tensor(bank_table(r),device=device)[None,:,:];vals,ptr=predict();passes+=1
    return dict(packets=packets,receipts=receipts,passes=passes)

def run(out,device):
    out.mkdir(parents=True,exist_ok=True)
    ref=dict(enumerate(helpers()));empty=np.zeros((N_BANK,32),np.float32)
    sources={m:[] for m in (False,True)}
    for ex in data("train"):
        for mem,rows in sources.items():
            env=world(ex,ref if mem else {});teacher=code(ex,mem)
            rows.append((request_features(ex.case.prompt),bank_table(env.step((vm.OBJECTS,))),encode(teacher)))
            corpus.checked(env,teacher)
            if not judge(ex,env):raise ValueError(ex.case.key)
    helper_rows=[(request_features("Return a file's "+attr),empty,encode(ref[i])) for i,attr in enumerate(ATTRS)]
    summary={}
    for seed in SEEDS:
        folder=out/str(seed);folder.mkdir(exist_ok=True)
        helper,hs=fit(helper_rows,seed,250,device,folder/"helper.safetensors")
        bank={};checks=[]
        for i,attr in enumerate(ATTRS):
            env=vm.Storage([]);rec=emit(helper,"Return a file's "+attr,env)
            target=vm.Storage([]);corpus.checked(target,ref[i])
            ok=env.dump()==target.dump();checks.append(dict(ok=ok,**rec))
            if ok:bank[i]=rec["packets"]
        counts={}
        with gzip.open(folder/"records.json.gz","wt") as log:
            print(json.dumps(dict(helpers=checks,training=hs)),file=log)
            for mem,rows in sources.items():
                name="memory" if mem else "inline"
                model,stats=fit(rows,seed,550,device,folder/(name+".safetensors"))
                for split in ("control","duplicate"):
                    cases=data(split);passed=0
                    for ex in cases:
                        env=world(ex,bank if mem else {})
                        record=emit(model,ex.case.prompt,env);ok=judge(ex,env);passed+=ok
                        print(json.dumps(dict(id=ex.case.key,arm=name,split=split,passed=ok,**record)),file=log)
                    counts[name+"_"+split]=[passed,len(cases)]
                counts[name+"_optimization"]=stats
        summary[str(seed)]=dict(helpers=len(bank),**counts)
        (out/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
        print(seed,{k:v for k,v in counts.items() if isinstance(v,list)},flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--device",default="cuda")
    a=p.parse_args();torch.set_num_threads(1);run(a.out,a.device)
