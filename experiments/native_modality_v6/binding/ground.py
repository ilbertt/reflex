"""Counterbalanced semantic event-role selection over recovered executable objects."""
import argparse
from dataclasses import replace
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from experiments.native_modality_v5 import suite
from experiments.native_modality_v5.event_abi import A,T
from experiments.native_modality_v5.device import World
from experiments.native_modality_v5.suite_cases import IMAGE,stable
from experiments.native_modality_v5.suite_oracle import verify
from experiments.native_modality_v5.subgraph.library import import_objects,features as executable_features,FEATURES
from . import ground_data as ds
from .device import BindingDevice,BIND,unpack,MAX_EVENTS,MAX_HANDLERS
from .net import arrays,D
from .study import read,save,sha,sync,SEEDS

MODES=("joint","roles","typed")
DONOR="image.2.6.0.2.40"

def recover(v5,seed):
    file=v5/"subgraph"/str(seed)/"library.json.gz";lib=read(file)
    donor=lib["donors"].get(DONOR)
    if not donor:raise ValueError(f"{seed}: no admitted training-only donor for {DONOR}")
    proof=next(r for r in lib["records"] if r["case"]==donor["case"])
    assert proof["admitted"] and proof["passed"] and proof["fresh_confirmed"]
    origin=next(c for c in suite.cases("train") if c.key==proof["case"])
    assert origin.prior is None and origin.law==DONOR
    for case in (origin,replace(origin,seed=stable("training-only-recheck."+origin.key))):
        world=suite.setup(case)
        assert [list(world.step(p)) for p in proof["generation"]["packets"]]==proof["generation"]["receipts"]
        assert suite.verify(case,world)["success"]
    roots=(donor["registered"]["2"],donor["registered"]["6"])
    sub={}
    def take(key):
        if key in sub:return
        sub[key]=lib["objects"][key]
        for _,_,child in sub[key]["deps"]:take(child)
    for k in roots:take(k)
    return sub,roots,dict(case=origin.key,law=origin.law,original_verified=True,reseed_verified=True,
                          digest=sha(file),roots=list(roots),objects=len(sub))

def fixture(item):
    c=item.c; init,_=suite.scenario(replace(c,spec=IMAGE))
    # A finite, equivalent arrival trace for every policy. Notification payloads identify the
    # current image/document. Initially ready work makes service-only lessons observable.
    init["jobs"]=[dict(id=20,file=10,work=0,priority=0,due=20,cost=10,memory=1,ready=0)]
    rng=random.Random(c.seed ^ 229);tape=[];now=0
    for cycle,load in enumerate((80,40,41,20,0)):
        sequence=list(range(1,8));rng.shuffle(sequence)
        for i,kind in enumerate(sequence):
            now+=rng.randint(1,4)
            file=12 if cycle==3 and i%2 else 10
            tape.append(((kind,now,file,0,load,0 if cycle==3 else 3,0),None))
    return init,tape

def state(item,sub):
    init,tape=fixture(item)
    w=World(init);loc=import_objects(w,sub,item.c.seed)
    device=BindingDevice(w,item.c.prompt,item.c.seed)
    return w,device,loc,(init,tape)

def inputs(cat):
    e,_,_=arrays(cat)
    grid=np.zeros((MAX_HANDLERS,FEATURES+2),np.float32)
    hs=cat[1]
    addrs,vec=executable_features([r[1:] for r in hs],True)
    byslot=dict(zip(addrs,vec))
    for j,r in enumerate(hs):
        grid[j,0]=1;grid[j,1]=r[3]/8
        if r[1] in byslot:grid[j,2:]=byslot[r[1]]
    return e,grid

def labels(item,cat,root_slots):
    types=np.array(item.pair,np.int64);ep=[];hp=[]
    for k,slot in zip(item.pair,root_slots):
        ep.append(0 if not k else 1+next(j for j,r in enumerate(cat[0]) if r[1]==k and r[4]))
        hp.append(-100 if not k else next(j for j,r in enumerate(cat[1]) if r[1]==slot))
    span=np.full(96,-100,np.int64);kind=span.copy()
    span[:len(item.roles)]=item.roles;kind[:len(item.category)]=item.category
    return types,np.array(ep),np.array(hp),span,kind

def train_arrays(sub,roots):
    rows=[]
    for item in ds.train():
        w,d,loc,f=state(item,sub);cat=unpack(d.discover());slots=[loc[key] for key in roots]
        ys=labels(item,cat,slots)
        rows.append((ds.features(item.c.prompt),*inputs(cat),*ys))
        for role,(k,slot) in enumerate(zip(item.pair,slots)):
            if k:
                ej=ys[1][role]-1;hj=ys[2][role]
                assert d.step([BIND,cat[0][ej][0],cat[1][hj][0],1])[0]==0
        if not verify(item.c,w,fixture=f)["success"]:raise AssertionError(item.c.key)
    return [np.stack(column) for column in zip(*rows)]

class Grounder(nn.Module):
    def __init__(self):
        super().__init__()
        self.term=nn.Linear(128,64)
        self.ctx=nn.GRU(64,48,batch_first=True,bidirectional=True)
        self.role=nn.Parameter(torch.randn(2,96)*.08)
        self.global_net=nn.Sequential(nn.Linear(192,96),nn.GELU(),nn.Linear(96,96))
        self.spans=nn.Linear(96,3);self.types=nn.Linear(96,8)
        self.classifier=nn.Linear(96,8)
        self.event_key=nn.Sequential(nn.Linear(D,48),nn.Tanh(),nn.Linear(48,96))
        self.handler_key=nn.Sequential(nn.Linear(FEATURES+2,48),nn.Tanh(),nn.Linear(48,96))
        self.hquery=nn.Linear(96,96);self.none=nn.Linear(96,1)
    def forward(self,words,events,handlers,mode):
        live=words.any(-1);h,_=self.ctx(self.term(words))
        common=self.global_net(torch.cat(((h*live[:,:,None]).sum(1)/live.sum(1,keepdim=True),h.masked_fill(~live[:,:,None],-1.e4).max(1).values),-1))
        spans=self.spans(h);types=self.types(h)
        if mode=="joint":q=common[:,None,:]+self.role[None]
        else:
            # The annotation channel exists only during training; the model finds each
            # span from normal tokens on every inference request without supplied boundaries.
            a=spans[:,:,1:].transpose(1,2).masked_fill(~live[:,None],-1e4).softmax(-1)
            q=a@h+self.role[None]+common[:,None,:]*.20
        canonical=self.classifier(q)
        e=torch.einsum("brd,bsd->brs",q,self.event_key(events))/4
        e=torch.cat((self.none(q),e.masked_fill(~events.any(-1)[:,None],-1e4)),2)
        hptr=torch.einsum("brd,bsd->brs",self.hquery(q),self.handler_key(handlers))/4
        return canonical,e,hptr.masked_fill(~handlers.any(-1)[:,None],-1e4),spans,types

def fit(folder,mode,seed,device,ds_arrays,origin):
    x,e,h,yy,ei,hi,span,kind=[torch.as_tensor(z,device=device) for z in ds_arrays]
    torch.manual_seed(seed);m=Grounder().to(device)
    # Reuse v5's learned input projection; the new decoder receives only neural request features.
    parent=load_file(str(origin));m.term.load_state_dict({k:parent["term."+k] for k in ("weight","bias")})
    opt=torch.optim.AdamW(m.parameters(),lr=.003);rng=np.random.default_rng(seed)
    sync(device)
    if device=="cuda":torch.cuda.reset_peak_memory_stats()
    then=time.perf_counter()
    for i in range(700):
        idx=rng.integers(len(x),size=32)
        a,b,c,s,t=m(x[idx],e[idx],h[idx],mode)
        event=b if mode=="typed" else a
        target=ei[idx] if mode=="typed" else yy[idx]
        loss=F.cross_entropy(event.flatten(0,1),target.flatten())+F.cross_entropy(c.flatten(0,1),hi[idx].flatten(),ignore_index=-100)
        if mode!="joint":
            # Balanced auxiliary objectives: rare mention tokens should not be drowned by surrounding prose.
            sw=torch.tensor([.15,1.,1.],device=device);tw=torch.tensor([.12]+[1.]*7,device=device)
            loss=loss+.6*F.cross_entropy(s.flatten(0,1),span[idx].flatten(),weight=sw,ignore_index=-100)+.45*F.cross_entropy(t.flatten(0,1),kind[idx].flatten(),weight=tw,ignore_index=-100)
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    sync(device);seconds=time.perf_counter()-then
    save_file({k:v.cpu().contiguous() for k,v in m.state_dict().items()},str(folder/"adapter.safetensors"))
    save(folder/"fit.json",dict(seed=seed,mode=mode,steps=700,batch=32,rows=len(x),seconds=seconds,
        source_term_sha256=sha(origin),parameters=sum(p.numel() for p in m.parameters()),examples_per_s=22400/seconds,
        peak_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None))
    return m.eval()

@torch.inference_mode()
def emit(model,mode,prompt,device_world):
    compute=next(model.parameters()).device
    sync(compute);start=time.perf_counter()
    discovery=list(device_world.discover());cat=unpack(discovery)
    x,e,h=[torch.as_tensor(z,device=compute)[None] for z in (ds.features(prompt),*inputs(cat))]
    c,p,handler,_,_=model(x,e,h,mode)
    es=(p if mode=="typed" else c)[0].argmax(-1).tolist();hs=handler[0].argmax(-1).tolist()
    packets=[];resolved=[];receipts=[]
    for cls,j in zip(es,hs):
        if cls==0:continue
        target=cat[1][j]
        if mode=="typed":
            event=cat[0][cls-1]
            packet=[BIND,event[0],target[0],target[2]]
            k=event[1] if event[4] else -1
        else:
            k=cls;packet=[int(A.REGISTER),k,target[1],target[2]]
        packets.append(packet);resolved.append([k,target[1],target[2]]);receipts.append(list(device_world.step(packet)))
    sync(compute)
    return dict(packets=packets,receipts=receipts,resolved=resolved,discovery=discovery,passes=1,seconds=time.perf_counter()-start)

def trial(m,mode,sub,roots,primary=True):
    rows=[]
    for item in ds.fresh() if primary else ds.transfer():
        w,d,loc,f=state(item,sub);g=emit(m,mode,item.c.prompt,d)
        gold=[[k,loc[root],1] for k,root in zip(item.pair,roots)]
        # For transfer, the donor still runs its *own* stride-2/cutoff-40 body.
        # Grade the binding alone using that body, then separately test exact request behavior.
        target=replace(item.c,spec=replace(item.c.spec,gate=40,stride=2))
        binding_execution=verify(target,w,fixture=f)
        requested=verify(item.c,w,fixture=f)
        rows.append(dict(case=item.c.key,prompt=item.c.prompt,cohort=item.c.cohort,layout_seed=item.c.seed,
             expected=gold,generation=g,exact_event=sorted(x[0] for x in gold)==sorted(x[0] for x in g["resolved"]),
             exact_association=sorted(gold)==sorted(g["resolved"]),order_exact=gold==g["resolved"],
             verified_body_execution=binding_execution["success"],requested_execution=requested["success"],
             execution=requested))
    return rows

def comparable(r):
    if isinstance(r,dict):return {k:comparable(v) for k,v in r.items() if k!="seconds"}
    if isinstance(r,(list,tuple)):return [comparable(x) for x in r]
    return r

def run(root,v5,device,replay):
    root.mkdir(exist_ok=True,parents=True);torch.set_num_threads(1);audit=ds.audit();result={}
    if not replay:save(root/"corpus.json",audit)
    else:assert read(root/"corpus.json")==audit
    for seed in SEEDS:
        sub,roots,origin=recover(v5,seed);training=None if replay else train_arrays(sub,roots)
        for mode in MODES:
            folder=root/f"{mode}-{seed}";folder.mkdir(exist_ok=True)
            if replay:
                model=Grounder().to(device);model.load_state_dict(load_file(str(folder/"adapter.safetensors")));model.eval()
            else:
                model=fit(folder,mode,seed,device,training,v5/"graph"/f"factored_inline-{seed}"/"adapter.safetensors")
            panels={"new_primary":trial(model,mode,sub,roots),"earlier_transfer":trial(model,mode,sub,roots,False)}
            r=dict(donor=origin,panels=panels)
            stats={k:dict(n=len(rows),**{field:sum(x[field] for x in rows) for field in ("exact_event","exact_association","order_exact","verified_body_execution","requested_execution")},
                 correct_events=sum(x["execution"]["correct_events"] for x in rows),offered=sum(x["execution"]["offered"] for x in rows)) for k,rows in panels.items()}
            if replay:
                old=read(folder/"records.json.gz")
                for k,rows in panels.items():
                    diffs=[row["case"] for row,saved in zip(rows,old["panels"][k],strict=True) if comparable(row)!=comparable(saved)]
                    stats[k]["cpu_differences"]=diffs
                    for item,saved in zip(ds.fresh() if k=="new_primary" else ds.transfer(),old["panels"][k],strict=True):
                        w,d,loc,f=state(item,sub)
                        assert list(d.discover())==saved["generation"]["discovery"]
                        assert [list(d.step(p)) for p in saved["generation"]["packets"]]==saved["generation"]["receipts"]
                        assert verify(item.c,w,fixture=f)==saved["execution"]
            else:save(folder/"records.json.gz",r);save(folder/"summary.json",stats)
            result[folder.name]=stats;print(folder.name,stats,flush=True)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--v5",type=Path,required=True)
    p.add_argument("--device",default="cuda");p.add_argument("--replay",action="store_true");p.add_argument("--metrics",type=Path)
    a=p.parse_args();d=run(a.out,a.v5,a.device,a.replay)
    if a.metrics:a.metrics.write_text(__import__("json").dumps(d,sort_keys=True,indent=2)+"\n")
