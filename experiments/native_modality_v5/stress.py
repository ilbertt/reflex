"""Re-execute fixed neural policies on a frozen event-order, capacity and arrival-process shift."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import random

from . import suite
from .event_abi import E
from .suite_cases import file_record,scenario
from .suite_oracle import verify


def shifted(c):
    rng=random.Random(c.seed ^ 0x4941)
    init,normal=scenario(c)
    parents=init["dirs"]
    prefix=[]
    def add(kind, load, mem, file=0, job=0, change=None):
        prefix.append(((int(kind),0,file,job,load,mem,0),change))
    if c.spec.family=="priority":
        classes=[0,1,rng.randint(0,1),rng.randint(0,1)]
        rng.shuffle(classes)
        for i,prio in enumerate(classes):
            id=700+i
            record=dict(id=id,file=10,priority=prio,due=20+i,cost=rng.choice([6,14,28]),
                        memory=rng.choice([1,2,3]),ready=rng.choice([0,5,11]),work=0)
            add(E.INPUT,100,0,job=id,change=("job",record))
    elif c.spec.family=="image":
        for i in range(2):
            f=file_record(rng,700+i,parents[-1-i],1,100,1)
            add(E.ARRIVAL,100,0,file=f["id"],change=("file",f))
            add(E.MODIFY,99,0,file=f["id"],change=("modify",(f["id"],rng.randbytes(len(f["data"])))))
    elif c.spec.family=="archive":
        for i,v in enumerate((5,3,7)):
            f=file_record(rng,700+i,parents[-1-i],2,2,v)
            add(E.ARRIVAL,98,1,file=f["id"],change=("file",f))
    elif c.spec.family=="duplicate":
        first=init["files"][0]
        for i in range(2):
            f=dict(first,id=700+i,name=f"new-{i}-{first['name']}")
            add(E.ARRIVAL,80,2,file=f["id"],change=("file",f))
    distractors=[(int(E.DEVICE),0,0,0,96,0,0),(int(E.COMPLETE),0,0,0,2,1,0)]
    inserted=[]
    for _ in range(3):inserted.extend(rng.sample(distractors,len(distractors)))
    base=prefix+[(e,None) for e in inserted[:2]]+normal[:2]+[(e,None) for e in inserted[2:]]+normal[2:]
    for k,load,mem in [(E.RESOURCE,100,0),(E.INPUT,39,1),(E.TIMER,41,0),(E.RESOURCE,0,2),
                       (E.INPUT,1,2),(E.TIMER,0,6),(E.RESOURCE,0,12),(E.INPUT,0,12)]:
        base.append(((int(k),0,0,0,load,mem,0),None))
    result=[];t=0
    for i,((k,_,fid,jid,load,mem,v),change) in enumerate(base):
        if i>=len(prefix) or i==0:t+=rng.choice([0,2,11,15])
        result.append(((k,t,fid,jid,load,mem,v),change))
    return init,result


def counts(results):
    return dict(n=len(results),success=sum(r["success"] for r in results),correct_events=sum(r["correct_events"] for r in results),
                offered=sum(r["offered"] for r in results),handled=sum(r["events"] for r in results),
                preserve=sum(r["data_preserved"] for r in results),limits=sum(r["resource_limits"] for r in results),
                completed=sum(r["jobs_completed"] for r in results),expected_completed=sum(r["jobs_expected"] for r in results),
                deadlines_met=sum(r["deadlines_met"] for r in results),deadlines=sum(r["deadlines"] for r in results))


def signature(tape):
    return tuple((e[0],change and change[0]) for e,change in tape)


def baseline():
    seen={signature(scenario(c)[1]) for c in suite.cases("train")}
    rows=[];blank=[];collisions=0;worst=0
    for c in suite.cases("test"):
        fixture=shifted(c)
        sig=signature(fixture[1])
        collisions+=int(sig in seen)
        worst=max(worst,len(sig))
        for mode in ("inline","memory"):
            w=suite.setup(c,suite.reference_library() if mode=="memory" else None)
            suite.apply(w,suite.teacher(c,arm=mode,world=w))
            r=verify(c,w,fixture=fixture)
            assert r["success"],(c.key,mode,[s for s in r["trace"] if not s["correct"]][:1])
            if mode=="inline":rows.append(r)
        from .device import World
        r=verify(c,World(fixture[0]),fixture=fixture)
        blank.append(r)
        assert not r["success"],c.key
    assert collisions==0
    return dict(reference=counts(rows),empty=counts(blank),train_shape_collisions=collisions,max_events=worst,
                verified_inline_and_memory_references=len(rows)*2)


def evaluate(folder):
    with gzip.open(folder/"records.json.gz","rt") as f:raw=json.load(f)
    trials=raw["panels"]["test/primary"]
    by_id={r["id"]:r for r in trials}
    results={}
    for c in suite.cases("test"):
        w=suite.setup(c,raw["bank"] if raw["arm"] in ("flat","typed","progressive") else None)
        g=by_id[c.key]["generation"]
        actual=[list(w.step(p)) for p in g["packets"]]
        assert actual==g["receipts"],(folder.name,c.key,"frozen policy differs")
        results[c.key]=verify(c,w,fixture=shifted(c))
    return dict(arm=raw["arm"],seed=raw["seed"],coverage=raw["coverage"],overall=counts(list(results.values())),
                cohorts={cohort:counts([results[c.key] for c in suite.cases("test") if c.cohort==cohort])
                         for cohort in sorted({c.cohort for c in suite.cases("test")})},
                passed=[key for key,v in results.items() if v["success"]])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--models",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();d={"reference_check":baseline(),"runs":{}}
    if a.models:
        for folder in sorted(a.models.iterdir()):
            if (folder/"records.json.gz").is_file():d["runs"][folder.name]=evaluate(folder)
        if not d["runs"]:raise ValueError("no model evidence found")
    s=json.dumps(d,indent=2,sort_keys=True)+"\n"
    a.out.write_text(s)
    print("verified stress baseline and",len(d["runs"]),"model configurations")
