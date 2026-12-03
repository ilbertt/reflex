"""Reproduce all device receipts, functional scores and optional fresh CPU neural decisions."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from . import suite
from .device import World
from .event_abi import A
from .model_codec import MEMORY, Assembly, decode
from .model_score import metrics, operands


def read(path):
    if path.suffix==".gz":
        with gzip.open(path,"rt") as f:return json.load(f)
    return json.loads(path.read_text())


def sha(w):return hashlib.sha256(w.dump()).hexdigest()


def same(a,b,label):
    if a!=b:raise ValueError(f"{label} differs")


def replay(world,r):
    same(sha(world),r["before_sha256"],"initial image")
    if len(r["packets"])!=len(r["receipts"]) or len(r["at_pass"])!=len(r["packets"]):raise ValueError("unpaired packets")
    if "tokens" in r:
        executable=[];pieces=[]
        for t in r["tokens"]:
            if t==Assembly.index["\n"]:
                try:executable.append(list(Assembly.parse(pieces)))
                except (KeyError,ValueError,IndexError):break
                pieces=[]
            elif t==1:break
            else:pieces.append(t)
        same(executable[:len(r["packets"])],r["packets"],"assembly parse")
    else:
        same(r["parsed_lines"],0,"native parser count")
        if any(any(type(n)!=int for n in p) for p in r["packets"]):raise ValueError("nonnumeric control action")
        if "native_decisions" in r:
            same(len(r["native_decisions"]),r["forward_passes"],"native head decision count")
            proposed=[decode(f) for f in r["native_decisions"][:len(r["packets"])]]
            for i,original,applied in r["oracle_edits"]:
                same(proposed[i],tuple(original),"original native proposal");proposed[i]=tuple(applied)
            same([list(p) for p in proposed],r["packets"],"numerical model-output transport")
    for p,result in zip(r["packets"],r["receipts"],strict=True):same(list(world.step(p)),result,"device receipt")
    same(sha(world),r["after_sha256"],"resulting image")
    return r


def prefix_outcomes(world,r,case):
    outcome={}
    idx=0
    for limit in (32,64,128,160):
        while idx<len(r["packets"]) and r["at_pass"][idx]<=limit:
            same(list(world.step(r["packets"][idx])),r["receipts"][idx],"capped dispatch")
            idx+=1
        score=suite.verify(case,world)
        outcome[str(limit)]=score["success"]
    return outcome


def check_run(folder):
    raw=read(folder/"records.json.gz");summary=read(folder/"summary.json")
    arm=raw["arm"];bank={}
    for (idx,prompt,packets),h in zip(suite.helpers(),raw["helpers"],strict=True):
        same((idx,prompt),(h["index"],h["prompt"]),"helper membership")
        env=World({});r=replay(env,h["generation"]);gold=World({});suite.apply(gold,packets)
        ok=r["stopped"] and env.catalog()==gold.catalog() and all(rc[0]==0 for rc in r["receipts"])
        same(ok,h["accepted"],"admission")
        if ok:bank[str(idx)]=[p for p in r["packets"] if p[0] not in (A.STATUS,A.DISCOVER)]
    same(bank,raw["bank"],"learned helper bank")
    primary_budget=Counter();trials=packets=events=0
    cohorts={}
    for key,rows in raw["panels"].items():
        split,condition=key.split("/")
        same([c.key for c in suite.cases(split)],[x["id"] for x in rows],"frozen membership")
        for c,row in zip(suite.cases(split),rows,strict=True):
            lib=bank if arm in MEMORY else None
            if condition=="teacher_library":lib=suite.reference_library()
            if condition=="missing_object":lib={k:v for k,v in bank.items() if int(k)!=3}
            env=suite.setup(c,lib)
            if key=="test/primary":
                counts=prefix_outcomes(World.load(env.dump()),row["generation"],c)
                primary_budget.update({k:int(v) for k,v in counts.items()})
            reference=suite.teacher(c,"memory" if arm in MEMORY else "inline",world=env)
            pred=replay(env,row["generation"]);score=suite.verify(c,env)
            same(score,row["execution"],"hidden event trajectory")
            sx,ex,ox=operands(pred["packets"]);sy,ey,oy=operands(reference)
            same([sx==sy,bool(sy),ex==ey,ox==oy],
                 [row[k] for k in ("slot_exact","slot_applicable","edge_exact","structure_exact")],"operand diagnosis")
            trials+=1;packets+=len(pred["packets"]);events+=score["events"]
        same(metrics(rows),summary[key],"panel summary")
        if key=="test/primary":
            for cohort in sorted({r["cohort"] for r in rows}):
                cohorts[cohort]=metrics([r for r in rows if r["cohort"]==cohort])
    for c,record in zip(suite.cases("demo"),raw["demos"],strict=True):
        pairs=iter(zip(record["requests"],record["generations"],strict=True))
        def action_source(prompt,world):
            expected,r=next(pairs);same(prompt,expected,"live request");return replay(world,r)
        observed=suite.live(c,action_source,bank if arm in MEMORY else None)
        same(observed,record,"live sessions")
    return dict(trials=trials,packets=packets,executions=events,helpers=len(bank),demos=len(raw["demos"]),
                common_pass_budget=dict(primary_budget),cohorts=cohorts)


def verify_weights(folder,device="cpu"):
    from .model_net import Policy
    from .model_run import learned_bank, generate, guard
    model,cfg=Policy.load(folder/"adapter.safetensors",device);arm=cfg["arm"]
    raw=read(folder/"records.json.gz")
    same((arm,cfg["seed"],cfg["coverage"]),(raw["arm"],raw["seed"],raw["coverage"]),"source adapter")
    def equal(predicted,observed):
        omitted={"seconds"}
        if "native_decisions" not in observed:omitted.add("native_decisions")
        return {k:v for k,v in predicted.items() if k not in omitted}=={k:v for k,v in observed.items() if k not in omitted}
    bank,helpers=learned_bank(model,arm)
    changed=[];different_outcome=[]
    for h,o in zip(helpers,raw["helpers"],strict=True):
        if not equal(h["generation"],o["generation"]) or h["accepted"]!=o["accepted"]:
            changed.append("helper-"+str(h["index"]))
    n=0
    # Stub every offline program source during standard neural evaluation.
    # Initial prior state can contain a reference policy; construct it before
    # entering the guarded inference-only section and never pass its law.
    for split in ("validation","test"):
        for c,o in zip(suite.cases(split),raw["panels"][split+"/primary"],strict=True):
            w=suite.setup(c,bank if arm in MEMORY else None)
            with guard(arm),patch.object(suite,"teacher",side_effect=AssertionError("teacher on deployed path")),patch.object(suite,"reference_library",side_effect=AssertionError("reference library on deployed path")):
                emitted=generate(model,c.prompt,w,arm)
            if not equal(emitted,o["generation"]):changed.append(c.key)
            if suite.verify(c,w)!=o["execution"]:different_outcome.append(c.key)
            n+=1
    return dict(primary=n,helper_count=len(helpers),different_actions=changed,different_functional_records=different_outcome)


def main():
    p=argparse.ArgumentParser();p.add_argument("folders",nargs="+",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--neural",action="store_true");p.add_argument("--strict",action="store_true")
    args=p.parse_args()
    if args.neural:
        import torch
        torch.set_num_threads(1)
    results={}
    for folder in args.folders:
        r=verify_weights(folder) if args.neural else check_run(folder)
        results[folder.name]=r
        print(folder.name,{k:v for k,v in r.items() if k!="cohorts"},flush=True)
    if args.out:args.out.write_text(json.dumps(results,sort_keys=True,indent=2)+"\n")
    if args.neural and args.strict and any(r["different_actions"] or r["different_functional_records"] for r in results.values()):
        raise SystemExit("saved CPU prediction disagreements")
if __name__=="__main__":main()
