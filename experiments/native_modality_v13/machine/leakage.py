"""Checked-i32 semantic screen of late tasks against prior executable graphs."""
import argparse
import gzip
import json
from pathlib import Path
from collections import defaultdict
from experiments.native_modality_v12.verification.archive import collect
from experiments.native_modality_v12.machine.cohort import points
from experiments.native_modality_v10.learn.oracle import value
from .lifetime import answer,CASES

def load(p):
    with (gzip.open(p,"rt") if p.suffix==".gz" else p.open()) as f:return json.load(f)
def scan(d10,d11,d12):
    pools=collect(d10,d11)
    tests=points();result={};examples={}
    for pool,items in pools.items():
        coll={k:[] for k in CASES}
        for (r,dep),name in items.items():
            for case in CASES:
                for x,y in tests:
                    s,v=answer(case,(x,y,0,0,0,0))
                    if value(r,x,y,0,0,dep)!=(None if s else v):break
                else:coll[case].append(name)
        result[pool]={"graphs":len(items),"undistinguished":coll}
    # Reconstruct installed v12 study objects with the recorded slot-zero setup.
    groups=defaultdict(dict)
    for p in (d12/"study").glob("[0-6]/*.gz"):
        rec=load(p)
        if "tx" not in rec:continue
        choice=rec["tx"]["selected"]
        if choice:
            prior=((rec.get("setup") or {}).get("selected") or {}).get("rows")
            if any(r[0]==12 for r in choice["rows"]) and not prior:raise ValueError(p)
            groups["v12_study"][json.dumps([choice["rows"],prior])]=str(p.name)
    # The notebook holds multiple callees. Use actual v12 guest receipts from its
    # 42-input checks as evidence, and compare the semantic family of each target.
    from experiments.native_modality_v12.machine.cohort import answer as earlier
    earlier_goals=set()
    for p in (d12/"machine/cohort").glob("*.gz"):
        rec=load(p)
        if rec["correct"]:earlier_goals.add(rec["case"])
    if not groups["v12_study"] or not earlier_goals:raise ValueError("missing v12 evidence")
    for group,entries in groups.items():
        coll={k:[] for k in CASES}
        for key,name in entries.items():
            rows,prior=json.loads(key)
            for k in CASES:
                if all(value(rows,x,y,0,0,prior)==(lambda r:None if r[0] else r[1])(answer(k,[x,y,0,0,0,0])) for x,y in tests):coll[k].append(name)
        result[group]=dict(graphs=len(entries),undistinguished=coll)
    result["v12_correct_notebook_targets"]=dict(graphs=len(earlier_goals),undistinguished={
        k:[name for name in sorted(earlier_goals) if all(earlier(name,[x,y,0,0,0,0])==answer(k,[x,y,0,0,0,0]) for x,y in tests)] for k in CASES})
    return dict(points=tests,pools=result,limitation="v12 notebook screening covers correctly installed later functions; remaining v12 notebook receipts are not exhaustively reconstructed.")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("v10","v11","v12","out"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args();a.out.write_text(json.dumps(scan(a.v10,a.v11,a.v12),indent=2)+"\n")
