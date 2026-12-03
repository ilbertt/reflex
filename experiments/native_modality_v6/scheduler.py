"""Whole-request score-program construction and independent typed event selection."""
import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path
import re
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file, load_file
from experiments.native_modality_v4.controller_codec import request_features,hash_index
from . import suite
from .schedule_abi import A, Op, E, Field

MODES=("joint","separate","typed","assembly")
SEEDS=(42,91,137)
W,N,H,CAP,TERMS=5,100,64,100,88
ABSENT,STOP=0,1
BODY_CAP=24

def words(prompt):
    tokens=re.findall(r"\d+|[^\W\d_]+|[^\s\w]",prompt.lower())
    x=np.zeros((TERMS,128),np.float32);numbers=np.full(TERMS,-1,np.int64)
    for i,term in enumerate(tokens[:TERMS]):
        k="^"+term+"$";x[i,hash_index(term)%128]+=2
        for j in range(len(k)-2):x[i,hash_index(k[j:j+3])%128]+=.5
        x[i]/=max(np.linalg.norm(x[i]),1.)
        if term.isdecimal() and len(term)<=4:numbers[i]=int(term)
    return request_features(prompt),x,numbers

def event_features(catalog):
    b=np.zeros((7,13),np.float32)
    for i,(_,kind,payload) in enumerate(catalog):
        b[i,kind-1]=1;b[i,7+payload]=1
    return b

def augment(case):
    l=case.law
    events=", ".join({1:"incoming work",2:"a timer firing",3:"worker completions",4:"worker failures",5:"user input",6:"capacity changes",7:"cancellations"}[int(k)] for k in l.events)
    field={Field.ACTIVE:"workers active",Field.CPU_MS:"ms of pool CPU time",Field.RSS_MIB:"MiB of pool memory"}[l.measure]
    clause=f"For {events}, prioritize {suite.NAMES[l.preferred]} work over the rest. Background work can proceed at {l.threshold} {field} or below."
    retry=" Try a failed job one more time." if l.retry else " Leave failed jobs stopped."
    return replace(case,prompt=("Replace my policy. " if case.revision else "")+clause+retry)

def support(reduced=False):
    base=suite.cases("train")
    if reduced:return base+base
    extra=[]
    for i,c in enumerate(base):
        x=augment(c)
        if c.law in (suite.A_PREF,suite.B_PREF) and i%2==0:
            who=suite.NAMES[c.law.preferred]
            x=replace(c,prompt=("Change the priority. " if c.revision else "")+
                      f"When the pool is busy, give {who} jobs first pick. Let other work run in the background when a worker is no longer occupied.")
        extra.append(x)
    return base+extra

class Lexical:
    tokens=["<pad>","<stop>","\n"]+[a.name for a in A]+[op.name for op in Op]+["event_"+e.name for e in E]+[str(i) for i in range(65)]
    index={x:i for i,x in enumerate(tokens)}
    @classmethod
    def encode(cls,code,cat):
        names={h:"event_"+E(k).name for h,k,_ in cat};out=[]
        for action,*args in code:
            values=[A(action).name]
            if action==A.ADD:values.append(Op(args.pop(0)).name)
            if action==A.BIND:values.append(names[args.pop(0)])
            values.extend(map(str,map(int,args)));values.append("\n")
            out.extend(cls.index[v] for v in values)
        return out+[1]
    @classmethod
    def parse(cls,line,cat):
        text=" ".join(cls.tokens[i] for i in line)
        parts=text.split();a=A[parts.pop(0)];p=[int(a)]
        if a==A.ADD:p.append(int(Op[parts.pop(0)]))
        if a==A.BIND:
            event=E[parts.pop(0).removeprefix("event_")]
            p.append(next(h for h,k,_ in cat if k==event))
        return p+[int(s) for s in parts]

def sequence(program,mode):
    if mode=="joint":return [*program,None]
    body=[p for p in program if p[0] not in (A.BIND,A.COMMIT)]
    groups=[*body,None]+[False]*(BODY_CAP-len(body)-1)
    if mode=="typed":return groups+[(A.COMMIT,),None]
    return groups+[p for p in program if p[0]==A.BIND]+[(A.COMMIT,),None]

def example(c,mode):
    cat=suite.catalog(c);prog=suite.teacher(c,cat);features=words(c.prompt)
    y=np.full((CAP,W),-100,np.int64);ptr=np.full(CAP,-100,np.int64)
    val=np.full(CAP,-100,np.int64);copy=np.full(CAP,-100,np.int64)
    kinds=np.array([k in c.law.events for _,k,_ in cat],np.float32)
    if mode=="assembly":
        tape=Lexical.encode(prog,cat)
        if len(tape)>CAP:raise ValueError(len(tape))
        y[:len(tape),0]=tape
    else:
        for i,p in enumerate(sequence(prog,mode)):
            if p is False:continue
            if p is None:y[i]=[STOP]+[ABSENT]*(W-1);continue
            y[i]=[int(t)+2 for t in p]+[ABSENT]*(W-len(p))
            if p[0]==A.BIND:
                ptr[i]=next(j for j,r in enumerate(cat) if r[0]==p[1]);y[i,1]=-100
            if p[0]==A.ADD and p[1]==Op.CONST:
                hits=np.flatnonzero(features[2]==p[2]);copy[i]=int(bool(len(hits)))
                if len(hits):val[i]=hits[0]
    return (*features,event_features(cat),np.array([c.revision],np.float32),y,ptr,kinds,copy,val)

class Learner(nn.Module):
    def __init__(self):
        super().__init__()
        self.sent=nn.Linear(1024,H)
        self.term=nn.Linear(128,H)
        self.window=nn.Conv1d(H,H,3,padding=1)
        self.revision=nn.Linear(1,H,bias=False)
        self.positions=nn.Embedding(CAP,H)
        self.state=nn.Sequential(nn.Linear(H*2,H*2),nn.GELU(),nn.Linear(H*2,H),nn.GELU())
        self.fields=nn.Linear(H,W*N);self.spell=nn.Linear(H,len(Lexical.tokens))
        self.ekey=nn.Linear(13,H)
        self.eptr=nn.Linear(H,H)
        self.event_readout=nn.Sequential(nn.Linear(H*3,H),nn.GELU(),nn.Linear(H,1))
        self.copy=nn.Linear(H,2)
    def forward(self,s,t,numbers,bank,rev):
        tokens=self.term(t);tokens=tokens+self.window(tokens.transpose(1,2)).transpose(1,2)
        ctx=self.sent(s)+self.revision(rev)
        key=self.ekey(bank)
        def attended(q):
            a=(q@tokens.transpose(1,2))/8
            return a.masked_fill(~t.any(-1)[:,None,:],-1e4).softmax(-1)@tokens
        q=ctx[:,None,:]+self.positions.weight[None,:,:]
        h=self.state(torch.cat((q,attended(q)),-1))
        ec=ctx[:,None,:].expand_as(key)
        intent=self.event_readout(torch.cat((key,ec,attended(key+ec)),-1)).squeeze(-1)
        pointer=self.eptr(h)@key.transpose(1,2)
        number=(h@tokens.transpose(1,2)).masked_fill(numbers[:,None,:]<0,-1e4)
        return self.fields(h).reshape(-1,CAP,W,N),self.spell(h),pointer,intent,self.copy(h),number

def fit(mode,seed,device,folder,reduced=False):
    rows=support(reduced)
    arrays=[torch.tensor(np.stack(z),device=device) for z in zip(*(example(c,mode) for c in rows))]
    torch.manual_seed(seed);m=Learner().to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=.0025,weight_decay=.001)
    rng=np.random.default_rng(seed)
    if device=="cuda":torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter();positions=0
    for _ in range(650):
        idx=rng.integers(len(rows),size=24)
        s,t,n,b,r,y,p,mask,c,v=[x[idx] for x in arrays]
        fields,lex,ptr,intent,copy,number=m(s,t,n,b,r)
        if mode=="assembly":loss=F.cross_entropy(lex.flatten(0,1),y[:,:,0].flatten(),ignore_index=-100)
        else:
            loss=F.cross_entropy(fields.reshape(-1,N),y.flatten(),ignore_index=-100)
            if mode=="typed":loss=loss+F.binary_cross_entropy_with_logits(intent,mask)
            else:loss=loss+F.cross_entropy(ptr.flatten(0,1),p.flatten(),ignore_index=-100)
            loss=loss+.25*F.cross_entropy(copy.flatten(0,1),c.flatten(),ignore_index=-100)
            if (v>=0).any():loss=loss+.25*F.cross_entropy(number.flatten(0,1),v.flatten(),ignore_index=-100)
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        positions+=int((y[:,:,0]>=0).sum())
    if device=="cuda":torch.cuda.synchronize()
    secs=time.perf_counter()-start;folder.mkdir(parents=True,exist_ok=True)
    save_file({k:w.cpu().contiguous() for k,w in m.state_dict().items()},str(folder/"adapter.safetensors"),
              metadata={"mode":mode,"seed":str(seed),"format":"reflex-v6-real-scheduler"})
    stat=dict(mode=mode,seed=seed,steps=650,reduced=reduced,parameters=sum(p.numel() for p in m.parameters()),
              optimization_s=secs,targets=positions,targets_per_s=positions/secs,peak_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None)
    (folder/"training.json").write_text(json.dumps(stat,indent=2,sort_keys=True)+"\n")

@torch.inference_mode()
def emit(m,mode,prompt,cat,revision):
    device=next(m.parameters()).device
    s,t,n=words(prompt);bank=event_features(cat)
    inputs=[torch.as_tensor(z,device=device)[None] for z in (s,t,n,bank,np.array([revision],np.float32))]
    if device.type=="cuda":torch.cuda.synchronize()
    tic=time.perf_counter();fields,lex,ptr,intent,copy,num=m(*inputs)
    packets=[];error=None;bits=[];raw=[]
    if mode=="assembly":
        raw=lex[0].argmax(-1).tolist();line=[]
        for token in raw:
            if token==1:break
            if token==2:
                try:packets.append(Lexical.parse(line,cat))
                except (KeyError,ValueError,IndexError,StopIteration):error="invalid assembly";break
                line=[]
            else:line.append(token)
        if line and not error:error="unfinished assembly line"
    else:
        raw=fields[0].argmax(-1).tolist();choices=ptr[0].argmax(-1).tolist()
        gates=copy[0].argmax(-1).tolist();literals=num[0].argmax(-1).tolist()
        bits=(intent[0]>0).int().tolist()
        for start,end in ([(0,CAP)] if mode=="joint" else [(0,BODY_CAP),(BODY_CAP,CAP)]):
            if start==BODY_CAP and mode=="typed":
                packets.extend([int(A.BIND),int(row[0])] for row,yes in zip(cat,bits) if yes)
            for i in range(start,end):
                tokens=raw[i]
                if tokens[0]==STOP:break
                p=[]
                for x in tokens:
                    if x==ABSENT:break
                    p.append(x-2)
                if p and p[0]==A.BIND:p=[int(A.BIND),int(cat[choices[i]][0])]
                if len(p)==3 and p[:2]==[A.ADD,Op.CONST] and gates[i] and n[literals[i]]>=0:p[2]=int(n[literals[i]])
                packets.append(p)
    return packets,dict(forward_passes=1,seconds=time.perf_counter()-tic,error=error,packet_count=len(packets),event_membership=bits,
                        representation=mode,head_output=raw)

def load_emitter(path,device="cpu"):
    from safetensors import safe_open
    path=Path(path)
    if path.is_dir():path=path/"adapter.safetensors"
    with safe_open(str(path),framework="pt") as f:mode=f.metadata()["mode"]
    m=Learner().to(device);m.load_state_dict(load_file(str(path)));m.eval()
    return lambda prompt,catalog_rows,revision:emit(m,mode,prompt,catalog_rows,revision)

def evaluate(folder,device):
    f=load_emitter(folder,device);rows=[]
    for split in ("validation","test","live"):
        for c in suite.cases(split):
            cat=suite.catalog(c);p,g=f(c.prompt,cat,c.revision)
            rows.append(dict(id=c.id,cohort=c.cohort,split=split,prompt=c.prompt,catalog=cat,
                             revision=c.revision,packets=p,generation=g,score=suite.check(c,p)))
    return rows

def write(path,d):
    path.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+"\n")

def compact(rows):
    return {s:{key:sum(r["score"][key] for r in rows if r["split"]==s) for key in ("success","event_exact","eligibility_exact","rank_exact","retry_exact","published")}
            for s in ("validation","test","live")}

def run(root,device,stage):
    root.mkdir(exist_ok=True,parents=True);valid=[]
    for mode,seed,reduced in [(m,s,False) for s in SEEDS for m in MODES]+[("typed",42,True)]:
        label=f"{mode}-{seed}"+("-reduced" if reduced else "")
        folder=root/label
        if stage=="fit":fit(mode,seed,device,folder,reduced);print("fitted",label,flush=True);continue
        rows=evaluate(folder,device)
        if stage=="evaluate":
            with gzip.open(folder/"records.json.gz","wt") as f:json.dump(rows,f,separators=(",",":"))
            write(folder/"summary.json",compact(rows))
        else:
            with gzip.open(folder/"records.json.gz","rt") as f:original=json.load(f)
            for new,old in zip(rows,original,strict=True):
                if new["packets"]!=old["packets"] or new["score"]!=old["score"]:raise ValueError((label,new["id"]))
                if mode!="assembly" and any(type(x) is not int for p in new["packets"] for x in p):raise AssertionError(label)
        score=compact(rows)
        if mode!="assembly" and not reduced:
            valid.append((-score["validation"]["success"],("typed","separate","joint").index(mode),SEEDS.index(seed),label))
        print(label,score,flush=True)
    if valid:
        selected=min(valid)[-1]
        if stage=="evaluate":write(root/"selection.json",dict(selected=selected,rule="validation successes, then typed/separate/joint, then seed order"))
        elif json.loads((root/"selection.json").read_text())["selected"]!=selected:raise ValueError("selection differs")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("fit","evaluate","replay"));p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cuda");a=p.parse_args();torch.set_num_threads(1);run(a.out,a.device,a.stage)
