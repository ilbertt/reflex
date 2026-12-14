"""Independent, post-decision v16 coverage and attribute intervention diagnostics."""
import hashlib
from itertools import combinations
import json
from pathlib import Path
import statistics
import sys
import tempfile

from experiments.native_modality_v16.study import oracle, score
from .build import engines, V16

AXES=("reduction","filter","transform","state")

def verify(root):
    hashes=json.loads((V16/"results/files.json").read_text())
    for name in ("native/native-detail.json","coder/generations.json"):
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==hashes[name]
    out=json.loads((root/"native/native-detail.json").read_text())
    table={tuple(item["attributes"]):item["inline"] for item in out["programs"]}
    assert len(table)==120
    with tempfile.TemporaryDirectory() as work:
        run,_,_=engines(Path(work))
        reachable={}
        # No model predictions or prior matches enter this exhaustive screening.
        for goal in oracle.GOALS:
            g=goal["id"]
            valid=set()
            samples=[(x,s,oracle.reference(g,x,s)) for x,s in oracle.cases(g)]
            assert len(samples)==64
            for key,rows in table.items():
                correct=True
                for xs,s,expected in samples:
                    rc,v,new,after,_=run(rows,xs,s)
                    if rc or after!=xs or (v,new)!=expected:correct=False
                if correct:valid.add(key)
            assert valid==set(map(tuple,out["semantic_matches"][g]))
            reachable[g]=valid
    text=score.evaluate(root/"coder")
    assert text["correct"]==15
    results=[]
    subsets=[s for n in range(1,5) for s in combinations(range(4),n)]
    rescues={"+".join(AXES[i] for i in subset):[0,0] for subset in subsets}
    hits={name:0 for name in AXES}
    records=out["runs"]["coder"]
    for row,diag in zip(records,text["rows"],strict=True):
        goal=row["goal"]
        assert (goal,row["wording"])==(diag["goal"],diag["wording"])
        valid=reachable[goal]
        logits=row["logits"]
        def loss(d):
            return -sum(axis[k] for axis,k in zip(logits,d,strict=True))
        order=sorted(table,key=lambda d:(loss(d),d))
        assert order[:8]==list(map(tuple,row["ranked"]))
        ranks=[i+1 for i,d in enumerate(order) if d in valid]
        assert [d["correct"] for d in row["candidates"]]==[d in valid for d in order[:8]]
        results.append(dict(goal=goal,wording=row["wording"],text=diag["status"],
            ranks=ranks,first=order[0],status=row["choices"]["top8"]["status"]))
        if not valid:continue
        for axis,key in enumerate(AXES):
            hits[key]+=int(any(d[axis]==order[0][axis] for d in valid))
        for subset in subsets:
            # Patch only complete tuples before execution. Retain all other
            # decisions and take repaired fields from ONE consistent solution.
            def patchable(candidate):
                return any(all(candidate[k]==target[k] for k in range(4) if k not in subset)
                           for target in valid)
            counters=rescues["+".join(AXES[i] for i in subset)]
            for j,limit in enumerate((1,8)):
                counters[j]+=int(any(map(patchable,order[:limit])))
    ranks=[r["ranks"][0] for r in results if r["ranks"]]
    assert len(ranks)==10 and min(ranks)>8
    return dict(n=len(results),teacher_text_pass=text["correct"],v16_native_top8_pass=sum(
        r["status"]=="correct" for r in results),reachable=len(ranks),
        all_program_case_checks=len(reachable)*120*64,
        unreachable_goals=sorted(g for g,v in reachable.items() if not v),
        rank_median=statistics.median(ranks),rank_min=min(ranks),rank_max=max(ranks),
        coverage={k:sum(r<=k for r in ranks) for k in (1,8,16,32,64,120)},
        first_attribute_hits_on_reachable=hits,oracle_coverage_on_reachable=rescues,
        oracle_columns=["first","any_of_eight"],records=results)

if __name__=="__main__":
    if not __debug__:sys.exit("Enable assertions for diagnosis")
    print(json.dumps(verify(Path(sys.argv[1])),indent=2,sort_keys=True))
