"""Fresh generations, compile receipts, actual CPL3 arithmetic, repeated use and semantic verdicts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import random
import statistics
import time
from .panel import cases,expected
from ..learn.oracle import evaluate,value,typed
from ..machine.transport import Terminal


def values(lines,name):
    return [[int(n,0) for n in s.split()[1:]] for s in lines if s.startswith(name+" ")]


def ask(dev,text):
    begin=time.monotonic_ns()
    lines=dev.request(text)
    return dict(lines=lines,wall_ms=(time.monotonic_ns()-begin)/1e6,
                total_ms=values(lines,"TOTAL")[0][0]/dev.cycles_per_ms,
                status=values(lines,"DONE")[-1][0],route=[x[0] for x in values(lines,"ROUTE")],
                profiles=values(lines,"PROFILE"),state=values(lines,"STATE")[-1])


def program(response):
    rows=[]
    for line in response["lines"]:
        if line.startswith("INFERENCE "):rows=[]
        if line.startswith("ROW "):rows.append(list(map(int,line.split()[1:])))
    if response["status"]==7:return []
    return rows if response["status"]==0 else None


def trial(dev,case,mode,example_count=0):
    dev.request("/reset")
    prior=case["prior_slot0"]
    if prior:
        dev.request("/mode 2");init=ask(dev,"Add x and y.")
        assert init["status"]==0 and values(dev.request("/run 3 2"),"RESULT")[0][3]==5
    dev.request("/use 1");dev.request("/mode "+str(mode))
    examples=[]
    if mode==6 and not case["ambiguous"]:
        for inputs in [(2,3,7,5),(-4,2,-3,8),(9,-2,4,-3)][:example_count]:
            label=expected(case["group"],*inputs)
            point=[*inputs,label]
            assert values(dev.request("/example "+" ".join(map(str,point))),"DONE")[-1][0]==0
            examples.append(point)
    resp=ask(dev,case["prompt"]);model=program(resp)
    verdict=evaluate(model,case)
    # Disposition matters: a malformed draft isn't a semantics-correct clarification.
    if case["ambiguous"]:verdict["exact"]=bool(resp["status"]==7 and model==[])
    seed=sum(map(ord,case["id"]))
    rng=random.Random(seed)
    last=0;execution=[]
    if resp["status"]==0:
        for i in range(10):
            x,y=rng.randint(-12,14),rng.randint(-15,15)
            if case["fold"]:
                seq=[rng.randint(-9,12) for _ in range(1+i%6)]
                if i==0:seq=[-3,4,5,6,7,8]
                text="/fold "+" ".join(map(str,seq))
                predicted=0;wanted=0
                for item in seq:
                    predicted=value(model,item,0,predicted,last,prior)
                    if predicted is None:break
                    wanted=expected(case["group"],item,0,wanted,last)
            else:
                text=f"/run {x} {y}"
                predicted=value(model,x,y,0,last,prior)
                wanted=None if case["ambiguous"] else expected(case["group"],x,y,0,last)
            ans=dev.request(text)
            code,slot,rev,got,count,fold,forwards=values(ans,"RESULT")[0]
            assert code==(6 if predicted is None else 0),(case,text,predicted,ans)
            if not code:assert got==predicted,(case["id"],model,text,last,got,predicted)
            execution.append(dict(text=text,status=code,actual=got,expected=wanted,prior_last=last,
                                  exec_cycles=values(ans,"EXEC")[0][0],forward_count=forwards))
            if code==0:last=got
        all_right=not case["ambiguous"] and all(z["status"]==0 and z["actual"]==z["expected"] for z in execution)
        if verdict["exact"]: assert all_right,(case["id"],model)
    else:all_right=bool(verdict["exact"])
    repeat=ask(dev,case["prompt"])
    if repeat["route"]==[0]:
        assert resp["status"]==0 and repeat["state"][1]==resp["state"][1] and repeat["state"][2]==last
    return dict(id=case["id"],group=case["group"],mode=mode,first=resp,again=repeat,
            program=model,verdict=verdict,sample_exact=all_right,executions=execution,examples=examples,tsc_per_ms=dev.cycles_per_ms)


def run(image,out,jobs,modes):
    panel=cases()
    def worker(sub):
        with Terminal(image,timeout=300) as dev:
            data=[]
            for i,c in sub:
                for mode in modes[i%len(modes):]+modes[:i%len(modes)]:
                    r=trial(dev,c,mode)
                    data.append(r)
                    print(c["id"],mode,r["first"]["status"],int(r["verdict"]["exact"]),flush=True)
            return data
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        groups=pool.map(worker,[list(enumerate(panel))[i::jobs] for i in range(jobs)])
        rows=sorted((r for g in groups for r in g),key=lambda r:(r["mode"],r["id"]))
    summary={}
    for m in modes:
        rs=[r for r in rows if r["mode"]==m]
        summary[str(m)]=dict(n=len(rs),exact=sum(r["verdict"]["exact"] for r in rs),
            equivalent_pairs=sum(all(r["verdict"]["exact"] for r in rs if r["group"]==g) for g in {r["group"] for r in rs}),
            installed=sum(r["first"]["status"]==0 for r in rs),fast=sum(r["first"]["route"]==[1] for r in rs),
            forward_passes=sum(p[7] for r in rs for p in r["first"]["profiles"]),
            compact_calls=sum(p[0]>0 for r in rs for p in r["first"]["profiles"]),repeat_cache_hits=sum(r["again"]["route"]==[0] for r in rs),
            repeat_forwards=sum(p[7] for r in rs for p in r["again"]["profiles"]),
            cold_median_ms=statistics.median(r["first"]["wall_ms"] for r in rs),
            repeat_median_ms=statistics.median(r["again"]["wall_ms"] for r in rs),
            actual_invocations=sum(len(r["executions"]) for r in rs),
            new_composition=sum(r["verdict"]["exact"] for r in rs if r["group"] in ("scaled-selection","squared-selection","absolute-gap")))
    out.mkdir(exist_ok=True,parents=True)
    (out/"records.json.gz").write_bytes(gzip.compress(json.dumps(rows,sort_keys=True,separators=(",",":")).encode(),mtime=0))
    (out/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print(summary)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--jobs",default=3,type=int,choices=(1,2,3,4));p.add_argument("--modes",default="0,1,2,3,4")
    a=p.parse_args();run(a.image,a.out,a.jobs,[int(s) for s in a.modes.split(",")])
