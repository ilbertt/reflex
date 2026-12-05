"""Paired acquisition, independent execution checks and cost accounting over serial."""
import argparse
import gzip
import json
import time
from pathlib import Path
from experiments.native_modality_v12.machine.cohort import checked,points,select,PROMPTS
from .transport import Terminal

CASES={
    "P":("product","sub","Subtract the original left reading from the product of the pair."),
    "Q":("sub","product","Scale the left-minus-right difference by the original left reading."),
    "R":("sum","product","Multiply the total of this pair by its original left reading."),
}
def scalar(name,x,y,a):
    if name=="P":return checked(checked(x*y)-x)
    if name=="Q":return checked(checked(x-y)*x)
    if name=="R":return checked(checked(x+y)*x)
    if name=="acc":return checked(a+x)
    if name=="weighted":return checked(a+checked(x*y))
    if name=="sum":return checked(x+y)
    if name=="product":return checked(x*y)
    if name=="sub":return checked(x-y)
    raise ValueError(name)
def answer(name,q):
    x,y,a,last,k,n=q
    try:
        v=scalar(name,x,y,a)
        if k:v=scalar(name,n,y,v if k==1 else a)
        return [0,v]
    except OverflowError:return [6,0]

def tx(t,text,name):
    start=time.monotonic_ns();begin=len(t.transcript);rows=t.request(text);questions=0;pool={}
    selected=None;reused=False
    while True:
        for i,line in enumerate(rows):
            if line.startswith("CANDIDATE "):
                j,src,rank,n=map(int,line.split()[1:])
                code=select(rows[i+1:i+1+n],"ROW");assert len(code)==n
                pool[j]=dict(rows=code,source=src,rank=rank)
        if select(rows,"REUSE"):
            reused=True;break
        q=select(rows,"QUESTION")
        if q:
            assert len(q)==1 and questions<4
            status,v=answer(name,q[0][1:]);questions+=1
            rows=t.request("/answer "+("overflow" if status else str(v)));continue
        ready=select(rows,"READY")
        if ready:
            rows=t.request("/confirm");assert select(rows,"INSTALL"),rows
            selected=pool[ready[0][0]];break
        assert select(rows,"ABSTAIN"),rows[-12:]
        break
    lines=[e["line"] for e in t.transcript[begin:] if e["direction"]=="guest"]
    return dict(selected=selected,reused=reused,questions=questions,seconds=(time.monotonic_ns()-start)/1e9,
        final_work=select(lines,"FINAL_WORK"),generate=select(lines,"GENERATE"),
        budgets=select(lines,"BUDGET_WORK"),actions=select(lines,"ACTION_COUNTS"),active_ticks=select(lines,"ACTIVE_TICKS"),compact_forwards=sum(g[3] for g in select(lines,"GENERATE")),forwards=sum(g[4] for g in select(lines,"GENERATE")))

def checks(t,name):
    count=0
    for i,(x,y) in enumerate(points()):
        a=7-i;l=5+i
        want=answer(name,[x,y,a,l,0,0]);obs=select(t.request(f"/probe {x} {y} {a} {l}"),"PROBE_RESULT")[0][-2:]
        count+=obs==want
    return count

def run(t,ident,mode):
    a,b,p=CASES[ident];start=len(t.transcript);stages=[]
    def config():
        for cmd in ("/reset",f"/memo {0 if mode==5 else mode}",f"/synth {3 if mode in (4,5) else 0}","/ask 3","/limits 8192 60000","/trace 1"):
            r=t.request(cmd);assert select(r,"DONE")[0][0]==0,(cmd,r)
    config()
    for slot,name,text in ((0,a,PROMPTS[a]),(1,b,PROMPTS[b]),(2,ident,p),(2,ident,p),(3,"acc","Keep a running total by adding the incoming x to the accumulator.")):
        if mode in (0,5):config()
        t.request(f"/use {slot}");stage=tx(t,text,name)
        stage.update(slot=slot,goal=name,checks=checks(t,name) if stage["selected"] or stage["reused"] else 0)
        stages.append(stage)
    regressions=[]
    for slot,name in enumerate((a,b)):
        t.request(f"/use {slot}");regressions.append(checks(t,name))
    return dict(cycles_per_ms=t.cycles_per_ms,sequence=ident,mode=mode,stages=stages,rechecks=regressions,check_count=len(points()),transcript=t.transcript[start:])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--image",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--modes",default="0,1,2,3,4");args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    for mode in map(int,args.modes.split(",")):
        for ident in CASES:
            with Terminal(args.image) as t:
                rec=run(t,ident,mode)
            with gzip.open(args.out/f"{ident}.{mode}.json.gz","wt") as f:json.dump(rec,f,separators=(",",":"))
            print(ident,mode,[s["checks"] for s in rec["stages"]],flush=True)
