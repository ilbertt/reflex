"""Look for historical semantic matches, including compiled callees and rejected proposals."""
import argparse
from collections import defaultdict
from pathlib import Path
import random

from experiments.native_modality_v10.learn.corpus import make_program
from experiments.native_modality_v10.learn.oracle import typed,value
from experiments.native_modality_v11.bench.panel import cases as earlier_cases
from experiments.native_modality_v11.study.experiment import read,write
from ..study.panel import cases
from .symbolic import key,solve

def collect(d10,d11):
    pools=defaultdict(dict)
    def add(pool,rows,callee,ident):
        if not rows or not typed(rows,callee):return
        dep=key(callee) if any(r[0]==12 for r in rows) else ()
        pools[pool].setdefault((key(rows),dep),ident)
    corp=read(d10/"learn/corpus.json.gz")
    links=read(d10/"learn/link/corpus.json.gz")
    held=read(d10/"learn/held.json")
    for p,samples in [("train",corp["train"]+links["train"]),("development",corp["dev"]+links["dev"]),
                      ("earlier_targets",held+links["held"]+read(d10/"learn/secondary-panel.json")+earlier_cases())]:
        for c in samples:add(p,c["rows"],c.get("prior_slot0"),c["id"])
    v10dep={r["id"]:r.get("prior_slot0") for r in held+links["held"]}
    refs={c["id"]:c for c in corp["train"]+corp["dev"]+links["train"]+links["dev"]+
          held+links["held"]+read(d10/"learn/secondary-panel.json")}
    def proposals(records,source):
        for r in records:
            dep=refs[r["id"]].get("prior_slot0")
            for field in ("rows","raw_rows","default_rows"):
                add("archived_proposals",r.get(field),dep,f"{source}/{r['id']}/{field}")
            for i,c in enumerate(r.get("candidates",[])):
                add("archived_proposals",c["rows"],dep,f"{source}/{r['id']}/{i}")
    for arm in ("foundation","compact","distilled"):
        for seed in (42,91,137):
            for split in ("support","dev","held"):
                name=f"learn/{arm}-{seed}/{split}.json.gz"
                proposals(read(d10/name),name)
    for f in sorted((d10/"learn/secondary").glob("*.json.gz")):
        for records in read(f).values():proposals(records,f.name)
    for seed in (42,91,137):
        for split,records in read(d10/f"learn/link/{seed}.json.gz").items():proposals(records,f"link/{seed}/{split}")
    examples=read(d10/"examples/guest-examples.json.gz")
    for group,records in [("panel",read(d10/"panel/records.json.gz")),("final",read(d10/"final-panel/records.json.gz")),*examples.items()]:
        for r in records:
            dep=refs[r["id"]].get("prior_slot0")
            if r["first"]["status"]==0:add("previously_installed",r["program"],dep,f"v10/{group}/{r['id']}")
    for boot in read(d10/"learn/link/guest.json.gz"):
        add("previously_installed",boot["callee_rows"],None,f"link/callee/{boot['group']}")
        for r in boot["cases"]:
            if r["install_status"]==0:add("previously_installed",r["emitted"],boot["callee_rows"],r["id"])
    for split,records in read(d10/"recall/records.json.gz").items():
        if isinstance(records,list):proposals(records,f"recall/{split}")
    for name in ("v10-candidates","linked-candidate-coverage"):
        for record in read(d11/f"gen/{name}.json.gz"):
            dep=v10dep[record["id"]]
            for k in ("initial","revision","feedback_revision","candidates"):
                for i,c in enumerate(record.get(k,[])):
                    add("archived_proposals",c["rows"],dep,f"v10/{record['id']}/{k}/{i}")
    for record in read(d11/"gen/candidate-origin-and-outputs.json.gz"):
        ident=record["id"];dep=v10dep[ident]
        for stage,w in record["waves"].items():
            for parent in w["parents"]:
                add("archived_proposals",parent["rows"],dep,f"archived-parent/{ident}/{stage}")
    v11dep={r["id"]:r.get("prior_slot0") for r in earlier_cases()}
    for record in read(d11/"study/comparisons.json.gz"):
        ident=record["id"];dep=v11dep[ident]
        for log in record["provenance"]:
            for rank,rows in log["parents"].items():
                add("archived_proposals",rows,dep,f"v11/{ident}/model-parent/{rank}")
        for k,arm in record["arms"].items():
            add("archived_proposals",arm["rows"],dep,f"v11/{ident}/arm/{k}")
        for k in ("initial","reserve"):
            for i,c in enumerate(record[k]):add("archived_proposals",c["rows"],dep,f"v11/{ident}/{k}/{i}")
        for k,tr in record["traces"].items():
            for i,c in enumerate(tr["pool"]):add("archived_proposals",c["rows"],dep,f"v11/{ident}/{k}/{i}")
    for name in ("study/guest","review"):
        for f in sorted((d11/name).glob("*.json.gz")):
            r=read(f);tx=r["transaction"];dep=v11dep[r["id"]]
            for i,c in tx["candidates"].items():add("archived_proposals",c["rows"],dep,f"v11/{name}/{f.stem}/{i}")
            if c:=tx.get("selected"):add("confirmed",c["rows"],dep,f"v11/{name}/{f.stem}")
    return pools

def probes():
    # This screen is used only to reject equivalence. Passing the screen always requires SMT.
    rng=random.Random(3849271)
    special=[-2147483648,-65536,-46341,-2,-1,0,1,2,3,46341,65536,2147483647]
    pairs=[(x,y,7,-5) for x in special for y in special]
    return pairs+[tuple(rng.randint(-200,200) for _ in range(4)) for i in range(32)]

def audit(d10,d11):
    pools=collect(d10,d11);points=probes()
    def signature(rows,dep,zero_acc):
        return tuple(value(rows,x,y,0 if zero_acc else acc,last,dep) for x,y,acc,last in points)
    screens=defaultdict(dict)
    for k,items in pools.items():
        for (r,dep),ident in items.items():
            for zero_acc in (False,True):
                screens[k,zero_acc].setdefault(signature(r,dep,zero_acc),[]).append((r,dep,ident))
    goals={c["group"]:(c["rows"],c.get("prior_slot0")) for c in cases() if not c["ambiguous"]}
    for ident,expr in zip("ABCDEF",("X X * Y +","X Y + X Y + *","X Y * Y -","X Y - Y *","X Y * X Y * *","X Y - X Y - *"),strict=True):
        goals["notebook-"+ident]=(make_program(expr,0,0),None)
    results={}
    for name,(r,dep) in goals.items():
        zero_acc=name.startswith("notebook-")
        sig=signature(r,dep,zero_acc);summary={}
        for k in pools:
            lookup=screens[k,zero_acc]
            coll=lookup.get(sig,[]);matched=[];unknown=[];different=[]
            for other,other_dep,ident in coll:
                proof=solve((key(r),),other,key(dep),other_dep,zero_acc)
                if proof["status"]=="unsat":matched.append(ident)
                elif proof["status"]=="unknown":unknown.append(ident)
                else:different.append(dict(id=ident,point=proof["point"]))
            summary[k]=dict(different_on_screen=len(pools[k])-len(coll),universal_matches=matched,solver_unknown=unknown,
                            further_counterexamples=different)
        results[name]=summary
    return dict(convention="checked scalar return and status, context-fixed pure callee; notebook /run constrains ACC to zero; excludes programs using other instruction sets",
                unique_per_pool={k:len(v) for k,v in pools.items()},screen_points=len(points),goals=results)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("v10","v11","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--check",action="store_true");a=p.parse_args()
    result=audit(a.v10,a.v11)
    if a.check:assert result==read(a.out)
    else:write(a.out,result)
    print(result["unique_per_pool"],{g:{k:len(s["universal_matches"]) for k,s in row.items()} for g,row in result["goals"].items()})
