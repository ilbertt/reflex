"""Audit typed graphs across released support, previous tests and archived executable candidates."""
import argparse
from collections import defaultdict
from pathlib import Path
from experiments.native_modality_v11.study.experiment import read,write
from experiments.native_modality_v11.bench.splits import shape
from experiments.native_modality_v11.bench.panel import cases as prior_cases
from experiments.native_modality_v10.learn.oracle import typed
from .cohorts import all_cases
from .verifier import Judge
from experiments.native_modality_v10.learn.oracle import value
from .panel import answer
from .panel import LO,HI

def tree(rows):
    # A conservative structural match permits commutative swaps, repeated leaves, and arbitrary literal values.
    if not rows:return None
    vals=[]
    for op,a,b,c in rows:
        if op<=5:t=(op,)
        elif op==11:t=(op,vals[a],vals[b],vals[c])
        elif op==12:t=(op,a,vals[b],vals[c])
        elif op in (6,8,10):t=(op,*sorted((vals[a],vals[b])))
        else:t=(op,vals[a],vals[b])
        vals.append(t)
    return vals[-1]

def program(o):
    return isinstance(o,list) and 0<len(o)<=16 and all(isinstance(z,list) and len(z)==4 and
               all(type(v) is int for v in z) and 1<=z[0]<=12 for z in o)

def nested(o,graph_field=False):
    if isinstance(o,list):
        if program(o):
            if graph_field:yield o
            return
        for v in o:yield from nested(v,graph_field)
    elif isinstance(o,dict):
        for k,v in o.items():
            if k in ("transcript","examples","first_error","checks","questions","inputs","outputs","answers","constraints","probes"):continue
            yield from nested(v,graph_field or k in ("rows","program","parents") or k.endswith(("_rows","_program")))

def audit(v10,v11):
    pools=defaultdict(list);phrases=defaultdict(set);square=[[1,0,0,0],[1,0,0,0],[8,0,1,0]]
    def add(part,rows,prompt=None):
        if prompt:phrases[part].add(prompt.strip().casefold())
        if rows and typed(rows,square):pools[part].append(rows)
    def addcases(part,rows):
        for r in rows:add(part,r["rows"],r["prompt"])
    base=read(v10/"learn/corpus.json.gz");link=read(v10/"learn/link/corpus.json.gz")
    for d in ("train","dev"):addcases("v10_"+d,base[d]+link[d])
    addcases("v10_test",read(v10/"learn/held.json")+read(v10/"learn/secondary-panel.json")+link["held"])
    addcases("v11_reference",prior_cases())
    files={"v10_candidate":[v10/"final-panel/records.json.gz",v10/"examples/guest-examples.json.gz",v10/"recall/records.json.gz",v10/"learn/link/guest.json.gz"],
           "v11_candidate":[v11/"study/comparisons.json.gz",v11/"gen/v10-candidates.json.gz",v11/"gen/linked-candidate-coverage.json.gz",
                            v11/"gen/candidate-origin-and-outputs.json.gz",*sorted((v11/"challenge").glob("*.json.gz"))]}
    for part,paths in files.items():
        for path in paths:
            for rows in nested(read(path)):add(part,rows)
    catalog={}
    for part,rs in pools.items():
        unique={tuple(map(tuple,r)) for r in rs}
        catalog[part]=dict(structures={shape(r) for r in unique},trees={tree(r) for r in unique},raw=unique)
    results=[];by_group={}
    for c in all_cases():
        p=c["rows"];info={}
        if c["group"] not in by_group:
            judge=Judge(c)
            if p:assert judge.score(p)["exact"],c["id"]
            screens=[(2,-3,7,-5),(3,3,1,7),(-1,5,0,9),(0,-2,-3,1),(LO,LO,1,0),(HI,-1,HI,1)]
            targets=[answer(c,*q) for q in screens] if p else []
            per_scope={}
            for part,v in catalog.items():
                matches=0
                for rows in v["raw"] if p else ():
                    if not typed(rows,c["prior_slot0"]):continue
                    if all(value(rows,*q,c["prior_slot0"])==val for q,val in zip(screens,targets)) and judge.score(rows)["exact"]:matches+=1
                per_scope[part]=matches
            by_group[c["group"]]=per_scope
        for part,v in catalog.items():
            info[part]=dict(finite_behavior_matches_under_held_callee=by_group[c["group"]][part],wording=c["prompt"].strip().casefold() in phrases[part],
                            exact_graph=tuple(map(tuple,p)) in v["raw"],parameterized_graph=shape(p) in v["structures"],canonical_tree=bool(p) and tree(p) in v["trees"])
        assert not any(v["wording"] for v in info.values()),c["id"]
        results.append(dict(id=c["id"],group=c["group"],cohort=c["cohort"],category=c["category"],scopes=info,
                    no_train_dev_tree=bool(p) and not any(info[k]["canonical_tree"] for k in ("v10_train","v10_dev","v11_reference")),
                    no_historical_tree=bool(p) and not any(v["canonical_tree"] for v in info.values()),
                    no_historical_graph=bool(p) and not any(v["parameterized_graph"] for v in info.values()),
                    no_historical_tested_behavior=bool(p) and not any(by_group[c["group"]].values())))
    return dict(records=results,unique_graphs={k:len(v["raw"]) for k,v in catalog.items()},limits=[
        "Same-ABI released v10/v11 data. Earlier controller actions target a different ABI.",
        "Canonical structure erases literal values and allows commutative swaps. This can merge distinct behaviors.",
        "Candidate archive search is conservative across callee contexts. Absence of a canonical tree is not a universal proof of semantic novelty.",
        "Finite behavior matches test historical graphs with the current task callee; they are an overlap diagnostic, not proof of equivalence or evidence that a system learned or installed those graphs."])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("v10","v11","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--replay",action="store_true");a=p.parse_args();d=audit(a.v10,a.v11)
    if a.replay:assert d==read(a.out)
    else:write(a.out,d)
    print(d["unique_graphs"],flush=True)
