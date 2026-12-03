"""Behavioral equivalence probes for the two held-out cross-capability policies."""
import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path
import random

from . import suite
from .event_abi import E
from .suite_oracle import verify

def boundary_fixture(c):
    rng=random.Random(c.seed ^ 128335)
    init,_=suite.scenario(c)
    now=0; next_id=1000;tape=[]
    def add(kind, load, *, mem=4, doc=False):
        nonlocal next_id,now
        change=None;fid=0
        if kind==E.ARRIVAL:
            fid=next_id;next_id+=16
            rec=suite.suite_cases.file_record(rng,fid,init["dirs"][-1],2 if doc else 1)
            change=("file",rec)
        elif kind==E.MODIFY:
            fid=12 if doc else 10
            old=next(f for f in init["files"] if f["id"]==fid)
            change=("modify",(fid,rng.randbytes(len(old["data"]))))
        now+=rng.randint(1,3)
        tape.append(((int(kind),now,fid,0,load,mem,0),change))
    law=c.spec
    # In each cycle there is work pending at both sides of the requested cutoff.
    for load in (law.gate,law.gate+1,law.gate-1,0,80):
        add(law.source,0)
        distract=[k for k in (E.TIMER,E.INPUT,E.RESOURCE,E.DEVICE,E.COMPLETE) if k!=law.wake]
        rng.shuffle(distract)
        for k in distract:add(k,0)
        add(law.wake,load,mem=0);add(law.wake,load);add(law.wake,0)
        add(law.source,20,doc=True);add(law.wake,0)
        add(E.MODIFY if law.source==E.ARRIVAL else E.ARRIVAL,0)
        add(law.wake,0)
    return init,tape

def execute(c,lib,packets,extra):
    w=suite.setup(c,lib)
    for p in packets:w.step(p)
    return verify(c,w,fixture=extra)["success"]

def readrows(path):
    with gzip.open(path,"rt") as f:return json.load(f)

def measure(root,groups=("models","graph")):
    cases=[c for c in suite.cases("test") if c.cohort=="cross_capability"]
    out=dict(controls=[],models={})
    for c in cases:
        fixture=boundary_fixture(c)
        good=execute(c,{},suite.teacher(c),fixture)
        train={r.law:r for r in suite.cases("train")}
        collisions=[]
        for key,row in train.items():
            ref=suite.teacher(replace(c,spec=row.spec,law=key))
            if execute(c,{},ref,fixture):collisions.append(key)
        if not good:raise ValueError("intended reference fails boundary probes")
        out["controls"].append(dict(id=c.key,law=c.law,events=len(fixture[1]),reference=good,training_laws=len(train),
                                    indistinguishable_training_laws=collisions))
    for group in groups:
        for folder in sorted((root/group).iterdir()):
            raw=readrows(folder/"records.json.gz")
            if group=="models":
                lib=raw["bank"] if raw["arm"] in ("flat","typed","progressive") else {}
                byid={r["id"]:r["generation"] for r in raw["panels"]["test/primary"]}
            else:
                meta=json.loads((folder/"fit.json").read_text())
                lib={h["slot"]:h["generation"]["packets"] for h in raw["helpers"] if h["accepted"]} if meta["mode"]=="factored_typed" else {}
                byid={r["case"]:r["generation"] for r in raw["rows"]}
            run={}
            for c in cases:
                run[c.key]=execute(c,lib,byid[c.key]["packets"],boundary_fixture(c))
            out["models"][folder.name]=dict(passed=sum(run.values()),n=len(run),cases=run)
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--groups",choices=("models","graph"),nargs="+",default=("models","graph"))
    a=p.parse_args();a.out.write_text(json.dumps(measure(a.data,a.groups),sort_keys=True,indent=2)+"\n")
