"""Fit and evaluate registration and dependency selection from a training-generated object bank."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from dataclasses import replace
import torch
from safetensors.torch import load_file

from .. import suite
from .. import suite_oracle
from ..suite_cases import revised,wording
from ..event_abi import A,Op,T
from ..model_net import Policy
from ..model_run import guard
from ..device import World
from .library import harvest,world_for,decode_library,FIRST,LAST
from .model import Constructor,emit,fit


def write(path,value):
    raw=json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    if path.suffix==".gz":
        with path.open("wb") as file,gzip.GzipFile(filename="",fileobj=file,mode="wb",mtime=0) as f:f.write(raw)
    else:path.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n")


def read(p):
    if p.suffix==".gz":
        with gzip.open(p,"rt") as f:return json.load(f)
    return json.loads(p.read_bytes())


def demo(c,fn,objects,canonical):
    prompts=[wording(c.spec), "Change the installed rule. "+wording(revised(c).spec,1)] if canonical else None
    used=[]
    def operate(prompt,w):
        actual=prompts[len(used)] if prompts else prompt
        used.append(actual)
        return fn(actual,w)
    result=suite_oracle.live(c,operate,world_factory=lambda case:world_for(case,objects)[0])
    result["model_prompts"]=used
    return result


def success(r):
    return r["execution"]["success"] and r["generation"]["stopped"]


def evaluate(model,bank,typed):
    objects=bank["objects"]
    rows=[]
    def fn(p,w):return emit(model,p,w,typed)
    with guard("typed"):
        for c in suite.cases("test"):
            w,locations=world_for(c,objects)
            g=fn(c.prompt,w)
            score=suite.verify(c,w)
            slots={v:k for k,v in locations.items()}
            rows.append(dict(case=c.key,cohort=c.cohort,prompt=c.prompt,generation=g,execution=score,
                        emitted_event_ids=[p[1] for p in g["packets"] if p[0]==A.REGISTER and len(p)>1],
                        selected_graphs=[slots.get(x) for x in g["selected"]]))
        demos=[dict(canonical=canonical,result=demo(c,fn,objects,canonical))
               for canonical in (False,True) for c in suite.cases("demo")]
    return dict(rows=rows,demos=demos)


def ceiling(bank):
    # Reference type IDs are supplied only in this offline, post-generation capacity diagnostic.
    # Test the first layout for each held law, up to 400 ordered graph pairs per layout.
    out={}
    for c in suite.cases("test"):
        if c.cohort!="cross_capability" or c.law in out:continue
        origin,_=world_for(c,bank["objects"])
        choices=sorted(row[0] for row in origin.catalog() if FIRST<=row[0]<=LAST and tuple(row[2:4])==(T.EVENT,T.VOID))
        trials=[];image=origin.dump()
        for a in choices:
            for b in choices:
                w=World.load(image)
                suite.apply(w,[(A.REGISTER,c.spec.source,a,1),(A.REGISTER,c.spec.wake,b,1)])
                measurement=suite.verify(c,w)
                trials.append([a,b,measurement["success"]])
                if measurement["success"] or len(trials)>=400:break
            if trials and (trials[-1][-1] or len(trials)>=400):break
        out[c.law]=dict(case=c.key,eligible=len(choices),maximum_pairs=len(choices)**2,trials=trials,
                        recovered=any(t[-1] for t in trials))
    return out


def summary(records):
    rows=records["rows"]
    return dict(n=len(rows),passed=sum(success(r) for r in rows),behavioral=sum(r["execution"]["success"] for r in rows),
                by_cohort={c:[sum(success(r) for r in rows if r["cohort"]==c),sum(r["cohort"]==c for r in rows)]
                           for c in sorted({r["cohort"] for r in rows})},
                correct_events=sum(r["execution"]["correct_events"] for r in rows),offered=sum(r["execution"]["offered"] for r in rows),
                passes=sum(r["generation"]["passes"] for r in rows),seconds=sum(r["generation"]["seconds"] for r in rows),
                demos=[dict(case=d["result"]["case"],canonical=d["canonical"],first=d["result"]["initial"],
                            changed=d["result"]["changed"],preserved=d["result"]["preserved_jobs"],pending=d["result"]["pending_at_change"],
                            rollback=d["result"]["rollback"],success=d["result"]["success"]) for d in records["demos"]])


def run(models,root,seed,device):
    folder=root/str(seed);folder.mkdir(parents=True,exist_ok=True)
    direct=models/f"direct-{seed}"/"adapter.safetensors"
    source,cfg=Policy.load(direct,device)
    if cfg["arm"]!="direct" or cfg["seed"]!=seed or cfg["coverage"]!="full":raise ValueError("unexpected source constructor")
    library=harvest(source)
    library["source_sha256"]=hashlib.sha256(direct.read_bytes()).hexdigest()
    write(folder/"library.json.gz",library)
    del source
    out=dict(direct_source=library["source_sha256"],harvest_trials=len(library["records"]),admitted=sum(r["admitted"] for r in library["records"]),
             donor_laws=list(sorted(library["donors"])),distinct_objects=len(library["objects"]),arms={})
    print(seed,"admitted",out["admitted"],"objects",len(library["objects"]),flush=True)
    for name in ("flat","typed"):
        m,receipt=fit(library,name=="typed",seed,device,folder/(name+".safetensors"))
        if m is None:
            out["arms"][name]=dict(training=receipt,score=None);continue
        records=evaluate(m,library,name=="typed")
        write(folder/(name+".records.json.gz"),records)
        out["arms"][name]=dict(training=receipt,score=summary(records))
        print(seed,name,out["arms"][name]["score"]["by_cohort"],flush=True)
    out["oracle_capacity"]=ceiling(library)
    write(folder/"summary.json",out)


def replay_trajectory(w,r):
    assert hashlib.sha256(w.dump()).hexdigest()==r["before"]
    assert all(type(v) is int for p in r["packets"] for v in p)
    assert [list(w.step(p)) for p in r["packets"]]==r["receipts"]
    assert hashlib.sha256(w.dump()).hexdigest()==r["after"]
    return r


def no_time(data):
    if isinstance(data,dict):return {k:no_time(v) for k,v in data.items() if k!="seconds"}
    if isinstance(data,(tuple,list)):return [no_time(v) for v in data]
    return data


def prediction_comparison(raw,fresh,library,typed):
    """Retain every changed neural packet and score; both raw computations remain independent."""
    from .library import features
    result=dict(test_cases=0,exact_test=0,equal_test_execution=0,equal_test_success=0,demos=0,exact_demos=0,
                equal_demo_outcome=0,test_differences=[],demo_differences=[])
    def compare_packets(case,gpu,cpu):
        w,slots=world_for(case,library)
        reverse={v:k for k,v in slots.items()}
        handles,observed=features(w.catalog(),typed)
        by_slot={h:observed[j] for j,h in enumerate(handles)}
        changes=[]
        for i in range(max(len(gpu["packets"]),len(cpu["packets"]))):
            a=gpu["packets"][i] if i<len(gpu["packets"]) else None
            b=cpu["packets"][i] if i<len(cpu["packets"]) else None
            if a==b:continue
            item=dict(position=i,gpu=a,cpu=b)
            if a and b and len(a)==len(b)==4 and a[:2]==b[:2]==[int(A.ADD),int(Op.CALL)]:
                x,y=a[2],b[2]
                item.update(gpu_graph=reverse.get(x),cpu_graph=reverse.get(y),
                            same_graph=x in reverse and reverse.get(x)==reverse.get(y),
                            same_visible_features=bool(x in by_slot and y in by_slot and (by_slot[x]==by_slot[y]).all()))
            changes.append(item)
        return dict(changed_packets=changes,gpu_after=gpu["after"],cpu_after=cpu["after"],
                    same_final_image=gpu["after"]==cpu["after"],gpu_stopped=gpu["stopped"],cpu_stopped=cpu["stopped"],
                    same_receipts=gpu["receipts"]==cpu["receipts"])
    def counts(row):
        return {k:row[k] for k in ("success","correct_events","offered","data_preserved","jobs_completed","deadlines_met","file_bindings_correct")}
    for c,a,b in zip(suite.cases("test"),raw["rows"],fresh["rows"],strict=True):
        result["test_cases"]+=1
        exact=no_time(a)==no_time(b);result["exact_test"]+=int(exact)
        result["equal_test_execution"]+=int(a["execution"]==b["execution"])
        result["equal_test_success"]+=int(a["execution"]["success"]==b["execution"]["success"])
        if not exact:
            score_a,score_b=a["execution"],b["execution"]
            result["test_differences"].append(dict(id=c.key,**compare_packets(c,a["generation"],b["generation"]),
                gpu_score=counts(score_a),cpu_score=counts(score_b),
                differing_correct_events=[i for i,(x,y) in enumerate(zip(score_a["trace"],score_b["trace"],strict=True)) if x["correct"]!=y["correct"]]))
    cases={c.key:c for c in suite.cases("demo")}
    for oa,ob in zip(raw["demos"],fresh["demos"],strict=True):
        a,b=oa["result"],ob["result"];case=cases[a["case"]]
        exact=no_time(a)==no_time(b);result["demos"]+=1;result["exact_demos"]+=int(exact)
        result["equal_demo_outcome"]+=int(a["success"]==b["success"])
        if not exact:
            def demo_score(x):
                return {k:x[k] for k in ("success","initial","changed","pending_at_change","preserved_jobs","rollback")}
            result["demo_differences"].append(dict(id=case.key,canonical=oa["canonical"],
                generations=[compare_packets(case,x,y) for x,y in zip(a["generations"],b["generations"],strict=True)],
                gpu_score=demo_score(a),cpu_score=demo_score(b),
                gpu_correct_events=[sum(v["correct"] for v in rows) for rows in a["phases"]],
                cpu_correct_events=[sum(v["correct"] for v in rows) for rows in b["phases"]]))
    return result


def verify_run(folder,fresh=True):
    lib=read(folder/"library.json.gz");out=read(folder/"summary.json")
    objects={};donors={};train={c.key:c for c in suite.cases("train") if c.prior is None}
    assert [r["case"] for r in lib["records"]]==sorted(train)
    for r in lib["records"]:
        c=train[r["case"]];w=suite.setup(c)
        g=r["generation"]
        assert [list(w.step(p)) for p in g["packets"]]==g["receipts"]
        passed=suite.verify(c,w)["success"]
        assert passed==r["passed"]
        if not (passed and g["stopped"] and all(rc[0]==0 for rc in g["receipts"])):
            assert not r["admitted"];continue
        from ..suite_cases import stable
        other=replace(c,seed=stable("training-only-recheck."+c.key))
        alt=suite.setup(other);suite.apply(alt,g["packets"])
        assert suite.verify(other,alt)["success"]==r["fresh_confirmed"]
        if r["admitted"]:
            assert r["fresh_confirmed"]
            regs=w.snapshot()["handlers"];assert len(regs)==2
            group,roots=decode_library(w.catalog(),[v[0] for v in regs.values()])
            assert {str(k):roots[v[0]] for k,v in regs.items()}==r["registered"]
            objects.update(group);donors.setdefault(c.law,dict(case=c.key,registered=r["registered"]))
    assert objects==lib["objects"] and donors==lib["donors"]
    result={};comparisons={}
    for name,configuration in out["arms"].items():
        if configuration["score"] is None:continue
        p=folder/(name+".safetensors")
        assert hashlib.sha256(p.read_bytes()).hexdigest()==configuration["training"]["sha256"]
        raw=read(folder/(name+".records.json.gz")); assert summary(raw)==configuration["score"]
        for c,r in zip(suite.cases("test"),raw["rows"],strict=True):
            assert (c.key,c.prompt)==(r["case"],r["prompt"])
            w,_=world_for(c,objects);replay_trajectory(w,r["generation"])
            assert suite.verify(c,w)==r["execution"]
        for d in raw["demos"]:
            case=next(c for c in suite.cases("demo") if c.key==d["result"]["case"])
            gs=iter(d["result"]["generations"])
            assert demo(case,lambda _,w:replay_trajectory(w,next(gs)),objects,d["canonical"])==d["result"]
        if fresh:
            m=Constructor();m.load_state_dict(load_file(str(p)));fresh_data=evaluate(m.eval(),lib,name=="typed")
            comparisons[name]=prediction_comparison(raw,fresh_data,objects,name=="typed")
        result[name]=configuration["score"]
    assert ceiling(lib)==out["oracle_capacity"]
    return dict(auxiliary=out,verified_arms=sorted(result),fresh_cpu=bool(fresh),cpu_prediction_audit=comparisons)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--models",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,91,137]);p.add_argument("--device",default="cuda")
    p.add_argument("--replay",action="store_true");p.add_argument("--metrics",type=Path)
    a=p.parse_args();torch.set_num_threads(1);results={}
    for seed in a.seeds:
        if a.replay:results[str(seed)]=verify_run(a.out/str(seed))
        else:run(a.models,a.out,seed,a.device)
    if a.metrics:write(a.metrics,results)
