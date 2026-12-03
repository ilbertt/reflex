"""Train, execute and independently replay all event-binding treatments."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from safetensors.torch import load_file,save_file
from experiments.native_modality_v5 import suite, graph_study as g
from experiments.native_modality_v5.event_abi import A,Op,T
from experiments.native_modality_v5.device import World
from experiments.native_modality_v5.model_codec import EDGE
from experiments.native_modality_v5.model_net import Policy
from experiments.native_modality_v5.model_run import generate,guard
from experiments.native_modality_v5.discriminate import boundary_fixture
from experiments.native_modality_v5.suite_oracle import verify
from . import data
from .device import BindingDevice, DISCOVER_BINDINGS, BIND, ADD_LITERAL, unpack
from .net import Net,POS,ROLES,REF,MODES,arrays,target,loss

SEEDS=(42,91,137)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):
    content=json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    if p.suffix==".gz":
        with p.open("wb") as stream,gzip.GzipFile(filename="",fileobj=stream,mode="wb",mtime=0) as f:f.write(content)
    else:p.write_bytes(content+b"\n")
def read(p):
    if p.suffix==".gz":
        with gzip.open(p,"rb") as f:return json.load(f)
    return json.loads(p.read_bytes())
def sync(dev):
    if str(dev).startswith("cuda"):torch.cuda.synchronize()

def setup(row):return suite.setup(row.case,{})
def fullcase(c):return data.Row(c)
def training(layout,mode):
    dataset=[]
    for row in data.support():
        c=row.case;w=setup(row)
        prog=data.teacher(row,w);suite.apply(w,prog)
        if row.role==0 and not suite.verify(c,w)["success"]:raise AssertionError(c.key)
        if row.role:
            regs=[tuple(p[1:]) for p in prog if p[0]==A.REGISTER]
            actual=w.snapshot()["handlers"]
            assert actual=={k:(slot,rev) for k,slot,rev in regs}
            # Verify delivery on a fresh synthetic tape, including nonselected events.
            from experiments.native_modality_v5.suite_oracle import external
            copy=World.load(w.dump())
            for event,update in suite.scenario(c)[1]:
                external(copy,update);rc=copy.deliver(event)
                assert rc[0]==0 and rc[2]==actual.get(event[0],(0,0))[0]
        catalog=unpack(BindingDevice(w,c.prompt,c.seed).discover())
        dataset.append((*g.language(c.prompt),*arrays(catalog),*target(prog,layout,catalog,mode=="typed")))
    return [np.stack(column) for column in zip(*dataset)]

def fit(folder,v5,mode,seed,device,steps=650):
    old=v5/"graph"/f"factored_inline-{seed}"
    layout=read(old/"fit.json")["layout"]
    corpus=training(layout,mode)
    channels=[torch.as_tensor(z,device=device) for z in corpus]
    torch.manual_seed(seed);m=Net().to(device)
    m.base.load_state_dict(load_file(str(old/"adapter.safetensors")))
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.001)
    rng=np.random.default_rng(seed)
    sync(device)
    if device=="cuda":torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter();positions=0
    for i in range(steps):
        ids=rng.integers(len(corpus[0]),size=24)
        args=[x[ids] for x in channels]
        out=m(*args[:5],mode)
        objective=loss(out,args[5:],mode)
        opt.zero_grad(set_to_none=True);objective.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        positions+=int((corpus[5][ids,:,0]>=0).sum())
    sync(device);seconds=time.perf_counter()-start
    folder.mkdir(parents=True,exist_ok=True)
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(folder/"adapter.safetensors"))
    meta=dict(mode=mode,seed=seed,layout=layout,updates=steps,batch=24,rows=len(corpus[0]),parameters=sum(p.numel() for p in m.parameters()),
              parent_sha256=sha(old/"adapter.safetensors"),adapter_sha256=sha(folder/"adapter.safetensors"),
              optimization_s=seconds,target_positions=positions,targets_per_s=positions/seconds,
              peak_cuda_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None)
    save(folder/"fit.json",meta)
    return m.eval(),meta

def numeric(p):return [int(x) for x in p]

@torch.inference_mode()
def emit(m,meta,prompt,w,seed):
    """No case labels, teachers, preferred handlers or target thresholds reach this function."""
    mode=meta["mode"];scope=BindingDevice(w,prompt,seed)
    device=next(m.parameters()).device
    packets=[];receipts=[];resolved=[];regs=[]
    def send(p,translated=None):
        p=numeric(p);reply=scope.step(p)
        packets.append(p);receipts.append(numeric(reply))
        if translated is not None:resolved.append(numeric(translated))
        return reply
    catalog=unpack(send([DISCOVER_BINDINGS]));before=time.perf_counter()
    x,terms=[torch.tensor(a,device=device)[None] for a in g.language(prompt)]
    def predict(cat):
        ev,h,v=[torch.tensor(z,device=device)[None] for z in arrays(cat)]
        return [r[0].argmax(-1).tolist() for r in m(x,terms,ev,h,v,mode)]
    fields,_,_,vp=predict(catalog)
    observed=0;offset=0;closing=[]
    for group,length in meta["layout"]:
        for i in range(offset,offset+length):
            if group[0]==2:break
            row=fields[i]
            if row[0]==g.STOP:break
            p=[]
            for t in row:
                if t==g.EMPTY:break
                p.append(t-2)
            if group[0]==3:
                closing.append(p);continue
            if mode=="typed" and row[:3]==[int(A.ADD)+2,int(Op.CONST)+2,REF]:
                lit=catalog[2][vp[i]] if vp[i]<len(catalog[2]) else (-1,-1)
                send([ADD_LITERAL,lit[0]],[int(A.ADD),int(Op.CONST),lit[1]])
            else:send(p,p)
            observed+=1
        offset+=length
    cat=unpack(send([DISCOVER_BINDINGS]));fields,ep,hp,_=predict(cat)
    for i in range(ROLES):
        row=fields[POS+i]
        if row[0]==g.STOP:break
        if mode=="typed" and row[0]==int(A.REGISTER)+2:
            ev=cat[0][ep[i]];h=cat[1][hp[i]] if hp[i]<len(cat[1]) else (-1,-1)
            p=[BIND,ev[0],h[0],row[3]-2]
            semantic=[int(A.REGISTER),ev[1] if ev[4] else -1,h[1],row[3]-2]
            regs.append(semantic);send(p,semantic)
        else:
            p=[]
            for t in row:
                if t==g.EMPTY:break
                p.append(t-2)
            if p and p[0]==A.REGISTER:regs.append(p)
            send(p,p)
    for p in closing:send(p,p)
    sync(device)
    return dict(packets=packets,receipts=receipts,resolved=resolved,registrations=regs,passes=2,
                construction_seconds=time.perf_counter()-before,body_packets=observed)

def parts(packets):
    return [p for p in packets if p and p[0] in (A.BEGIN,A.ADD,A.SAVE)],[p for p in packets if p and p[0]==A.REGISTER]

def score(row,w):
    result=suite.verify(row.case,w);out=dict(success=result["success"],events=result["events"],offered=result["offered"],
                correct_events=result["correct_events"],preservation=result["data_preserved"],within_limits=result["resource_limits"])
    if row.case.cohort in ("fresh_binding","cross_capability"):
        hard=verify(row.case,w,fixture=boundary_fixture(row.case));out["boundary"]=hard["success"]
        out["success"] = out["success"] and hard["success"]
    return out

def interventions(row,rec):
    gold=data.teacher(row,setup(row))
    reference,regs=parts(gold);body,pred=parts(rec["resolved"])
    def same(p,q):return [list(z) for z in p]==[list(z) for z in q]
    def effective(mode):
        w=setup(row);defn=body;bindings=[list(p) for p in pred]
        if mode in ("oracle_body","reference"):defn=reference
        if mode in ("oracle_binds","reference"):bindings=regs
        if mode in ("event","handler","revision"):
            i={"event":1,"handler":2,"revision":3}[mode]
            for j,p in enumerate(bindings):
                if j<len(regs) and len(p)>i:p[i]=regs[j][i]
        if mode in ("threshold","edges","guards","ordering"):
            blocks=[];buf=[];refbuf=[];reference_blocks={}
            for p in reference:
                refbuf.append(list(p))
                if p[0]==A.SAVE:reference_blocks[p[1]]=refbuf;refbuf=[]
            for p in body:
                buf.append(list(p))
                if p[0]!=A.SAVE or len(p)<2:continue
                ref=reference_blocks.get(p[1],[])
                if mode=="ordering":
                    # Preserve every supplied instruction and operand. Reorder only matched op occurrences.
                    adds=[q for q in buf if len(q)>=2 and q[0]==A.ADD]
                    ordered=[]
                    for q in ref:
                        if q[0]==A.ADD:
                            idx=next((k for k,z in enumerate(adds) if z[1]==q[1]),None)
                            if idx is not None:ordered.append(adds.pop(idx))
                    seq=iter(ordered+adds)
                    buf=[next(seq) if len(q)>=2 and q[0]==A.ADD else q for q in buf]
                else:
                    # Align operations by position within the same destination block; never add a node.
                    for ix,(q,z) in enumerate(zip(buf,ref)):
                        if len(q)<2 or q[:2]!=z[:2] or q[0]!=A.ADD:continue
                        if mode=="threshold" and q[1]==Op.CONST and z[2]==row.case.spec.gate:buf[ix]=z
                        if mode=="edges":
                            for f in EDGE.get(q[1],()):
                                if 2+f<min(len(q),len(z)):q[2+f]=z[2+f]
                        if mode=="guards" and q[1] in (Op.LE,Op.EQ,Op.LT,Op.CALL_IF,Op.EACH_JOB,Op.START_IF):buf[ix]=z
                blocks+=buf;buf=[]
            defn=blocks+buf
        for p in [(A.TX_BEGIN,),*defn,*bindings,(A.TX_COMMIT,)]:w.step(tuple(map(int,p)))
        return score(row,w)["success"]
    return dict(exact_events=sorted(p[1] for p in regs)==sorted(p[1] for p in pred if len(p)>=2),
                exact_association=sorted(map(tuple,regs))==sorted(map(tuple,pred)),
                body_exact=same(body,reference),
                assisted={k:effective(k) for k in ("event","handler","revision","threshold","guards","edges","ordering","oracle_binds","oracle_body","reference")})

def evaluate(m,meta):
    rows=[]
    for split,panel in (("original",list(map(fullcase,suite.cases("test")))),("fresh",data.fresh())):
        for row in panel:
            c=row.case;w=setup(row);rec=emit(m,meta,c.prompt,w,c.seed)
            rows.append(dict(split=split,case=c.key,cohort=c.cohort,law=c.law,prompt=c.prompt,seed=c.seed,
                             generation=rec,outcome=score(row,w),**interventions(row,rec)))
    return rows

def compare(rows):
    groups={"original":[r for r in rows if r["split"]=="original"],"fresh":[r for r in rows if r["split"]=="fresh"]}
    groups.update({c:[r for r in rows if r["cohort"]==c] for c in ("cross_capability","wording","preference","duplicate","familiar")})
    groups.update({f"fresh_gate_{n}":[r for r in groups["fresh"] if f".{n}." in r["case"]] for n in (35,40)})
    out={}
    for k,rs in groups.items():
        out[k]=dict(n=len(rs),passed=sum(r["outcome"]["success"] for r in rs),
                    exact_events=sum(r["exact_events"] for r in rs),exact_association=sum(r["exact_association"] for r in rs),
                    body_exact=sum(r["body_exact"] for r in rs),
                    assisted={m:sum(r["assisted"][m] for r in rs) for m in rs[0]["assisted"]})
    return out

def old_baselines(v5,out,device):
    results={}
    for seed in SEEDS:
        for kind in ("direct","typed","assembly","factored_inline"):
            old=v5/("graph" if kind=="factored_inline" else "models")/f"{kind}-{seed}"
            outcomes=[]
            if kind=="factored_inline":
                model=g.GraphModel(160).to(device);model.load_state_dict(load_file(str(old/"adapter.safetensors")));model.eval();meta=read(old/"fit.json");bank={}
            else:
                model,_=Policy.load(old/"adapter.safetensors",device);bank=read(old/"records.json.gz")["bank"] if kind=="typed" else {}
            for row in data.fresh():
                c=row.case;w=suite.setup(c,bank)
                if kind=="factored_inline":r=g.emit(model,meta,c.prompt,w)
                else:
                    with guard(kind):r=generate(model,c.prompt,w,kind)
                regs=parts(r["packets"])[1];gold=parts(data.teacher(row,setup(row)))[1]
                outcomes.append(dict(case=c.key,packets=r["packets"],receipts=r["receipts"],score=score(row,w),
                    exact_events=sorted(p[1] for p in gold)==sorted(p[1] for p in regs if len(p)>=2),
                    exact_association=sorted(map(tuple,regs))==sorted(map(tuple,gold))))
            name=f"{kind}-{seed}"
            save(out/(name+".json.gz"),outcomes)
            results[name]=dict(n=len(outcomes),passed=sum(x["score"]["success"] for x in outcomes),exact_events=sum(x["exact_events"] for x in outcomes),
                               exact_association=sum(x["exact_association"] for x in outcomes))
            print(name,results[name],flush=True)
    save(out/"baseline.json",results)

def run(a):
    dev=a.device;torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    if a.stage=="baselines":
        old_baselines(a.v5,a.out,dev);return
    corpus=data.audit()
    if a.stage!="replay":save(a.out/"corpus.json",corpus)
    else:assert corpus==read(a.out/"corpus.json")
    for seed in SEEDS:
        for mode in MODES:
            folder=a.out/f"{mode}-{seed}"
            if a.stage in ("fit","both"):fit(folder,a.v5,mode,seed,dev)
            if a.stage not in ("evaluate","both","replay"):continue
            meta=read(folder/"fit.json");m=Net().to(dev)
            m.load_state_dict(load_file(str(folder/"adapter.safetensors")));m.eval()
            rows=evaluate(m,meta)
            if a.stage=="replay":
                old=read(folder/"records.json.gz");assert len(old)==len(rows)
                for x,y in zip(old,rows,strict=True):
                    x["generation"].pop("construction_seconds");y["generation"].pop("construction_seconds")
                    if x!=y:raise ValueError((folder.name,x["case"]))
                assert compare(rows)==read(folder/"summary.json")
            else:
                save(folder/"records.json.gz",rows);save(folder/"summary.json",compare(rows))
            print(folder.name,compare(rows)["fresh"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--v5",type=Path)
    p.add_argument("--device",default="cuda");p.add_argument("--stage",choices=("fit","evaluate","both","replay","baselines"),default="both")
    run(p.parse_args())
