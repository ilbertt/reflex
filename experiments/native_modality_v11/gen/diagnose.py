"""Compute v10 counterfactual coverage and diagnosis from fresh numerical hypotheses."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import tempfile
from .host import Generator,read_features
from experiments.native_modality_v10.bench.panel import cases
from experiments.native_modality_v10.learn.oracle import evaluate,sampled,value
from experiments.native_modality_v10.learn.study import load


def verdict(program,case):
    return evaluate(program,case)["exact"] if program else False


def outcome(program,q,prior):
    y=value(program,*q,prior)
    return (6,0) if y is None else (0,y)


def first_counterexample(pool,case):
    # Diagnostic upper bound only. Inspect hidden truth to locate a single scalar observation
    # refuting the entire first pool. The generator receives this one numeric reply only.
    gold,prior=case["rows"],case.get("prior_slot0")
    for inputs in sampled(case):
        answer=outcome(gold,inputs,prior)
        if all(outcome(c["rows"],inputs,prior)!=answer for c in pool):
            return [*inputs,*answer]
    return None


def run(root):
    features=read_features(root/"learn/held-features.npz")
    old=load(root/"final-panel/records.json.gz")
    rows=[];stats=Counter()
    with tempfile.TemporaryDirectory() as tmp:
        gen=Generator(root,features,tmp)
        for case in cases():
            text=case["prompt"];prior=case.get("prior_slot0")
            p0=gen.generate(text,bool(prior),0,16,callee=prior)
            p1=gen.generate(text,bool(prior),1,32,callee=prior)
            cache=next(r for r in old if r["id"]==case["id"] and r["mode"]==3)
            row=dict(id=case["id"],group=case["group"],ambiguous=case["ambiguous"],prompt=text,
                     cache_reuse=cache["again"]["route"]==[0],cache_correct=cache["verdict"]["exact"] if cache["again"]["route"]==[0] else None)
            for k in ("compact","foundation"):
                pred=gen.greedy(text,k);row[k+"_greedy"]=dict(rows=pred["rows"],exact=evaluate(pred["rows"],case)["exact"])
            if case["ambiguous"]:
                row["excluded_executable_coverage"]=True;rows.append(row);continue
            for key,cs in (("initial",p0),("revision",p1)):
                row[key]=[dict(**c,exact=verdict(c["rows"],case)) for c in cs]
            cap16=any(c["exact"] for c in row["initial"])
            for cap in (1,5,16):
                stats[f"initial_at_{cap}"]+=any(x["exact"] for x in row["initial"][:cap])
            for cap in (1,5,16,32):
                stats[f"cumulative_16_plus_{cap}"]+=cap16 or any(x["exact"] for x in row["revision"][:cap])
            stats["cumulative_direct_only"]+=cap16 or any(x["exact"] and x["source"]<4 for x in row["revision"])
            stats["cumulative_with_edits"]+=cap16 or any(x["exact"] for x in row["revision"])
            answer=first_counterexample(p0,case) if not cap16 else None
            if answer is not None:
                refined=gen.generate(text,bool(prior),1,32,answers=[answer],callee=prior)
                row["oracle_disjoint_single_probe"]=answer
                row["feedback_revision"]=[dict(**c,exact=verdict(c["rows"],case)) for c in refined]
                row["revision_stats"]=gen.last_stats
                stats["empty_initial_witness"]+=1
                stats["rescued_with_single_witness"]+=any(x["exact"] for x in row["feedback_revision"])
            rows.append(row)
    return dict(executable_goals=sum(not r["ambiguous"] for r in rows),ambiguous=sum(r["ambiguous"] for r in rows),
                compact_greedy_exact=sum(r["compact_greedy"]["exact"] for r in rows),foundation_greedy_exact=sum(r["foundation_greedy"]["exact"] for r in rows),
                reused=sum(r["cache_reuse"] for r in rows),incorrect_reused=sum(r["cache_correct"] is False for r in rows),
                coverage=stats),rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v10",required=True,type=Path);p.add_argument("--out",required=True,type=Path);p.add_argument("--check",action="store_true")
    a=p.parse_args();stats,rows=run(a.v10);a.out.mkdir(exist_ok=True,parents=True)
    for name,obj in (("v10-diagnosis.json",stats),("v10-candidates.json.gz",rows)):
        path=a.out/name;data=json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
        if path.suffix==".gz":data=gzip.compress(data,mtime=0)
        if a.check:assert json.loads(gzip.decompress(path.read_bytes()) if path.suffix==".gz" else path.read_bytes())==json.loads(gzip.decompress(data) if path.suffix==".gz" else data)
        else:path.write_bytes(data)
    print(stats)
