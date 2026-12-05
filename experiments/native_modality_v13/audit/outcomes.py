"""Recompute the complete hidden-output vectors for each distinct admitted graph and context."""
import argparse
from collections import Counter
import json
from pathlib import Path
from experiments.native_modality_v11.study.experiment import read,write
from experiments.native_modality_v11.study.oracle import candidate_answer
from experiments.native_modality_v10.learn.oracle import value
from ..study.verifier import Judge
from ..study.panel import cases,answer
from .holdout import fingerprint

def outcomes(c,j,rows):
    errors=Counter();observations=[];sequences=[];n=0
    for (kind,q),expected in zip(j.visits,j.gold,strict=True):
        st,v=candidate_answer(rows,q,c["prior_slot0"])
        observations.append(None if st else v);n+=1
        if (st,v)!=expected:errors[kind]+=1
    for seq in j.seqs:
        actual=gold=0;last=ref_last=-5;steps=[]
        for x in seq:
            a=answer(c,x,-3,gold if c["fold"] else 0,ref_last)
            b=value(rows,x,-3,actual if c["fold"] else 0,last,c["prior_slot0"])
            steps.append((a,b));n+=1
            if a!=b:errors["long-fold" if c["fold"] else "long-state"]+=1
            if c["fold"]:
                if a is None or b is None:break
                gold,actual=a,b
            else:
                if a is not None:ref_last=a
                if b is not None:last=b
        if not seq and c["fold"]:n+=1
        sequences.append(steps)
    return dict(rows=rows,scalar_and_two_event_outputs=observations,long_sequence_expected_actual=sequences,checks=n,errors=errors)

def run(root):
    groups={};lookup={c["id"]:c for c in cases()};judges={};receipts={};total=0;instances=0
    files=sorted(list(root.glob("exec-*/*.json.gz"))+list(root.glob("wall-*/*.json.gz")))
    for path in files:
        r=read(path);c=lookup[r["id"]]
        if r.get("setup_failed"):continue
        tx=r["tx"];name=c["group"]
        if name not in judges:judges[name]=Judge(c)
        j=judges[name]
        g=groups.setdefault(name,dict(inputs=j.visits,expected=j.gold,seq=j.seqs,graphs={}))
        references={}
        for i,k in tx["candidates"].items():
            graph=k["rows"];ident=fingerprint(graph);test=r["candidate_scores"][i]
            if not c["ambiguous"]:
                if ident not in g["graphs"]:g["graphs"][ident]=outcomes(c,j,graph)
                obs=g["graphs"][ident]
                assert test["errors"]==obs["errors"] and test["test_count"]==obs["checks"] and test["exact"]==(not obs["errors"])
            else:assert test["test_count"]==0 and not test["exact"]
            instances+=1;total+=test["test_count"]
            references[i]=[ident,[candidate_answer(graph,q["probe"],c["prior_slot0"]) for q in tx["questions"]]]
        receipts[path.relative_to(root).as_posix()]=references
    return dict(encoding="Null = checked overflow. Long-sequence pairs are expected/actual. Input vector bank repeats per group; confirmation predictions are post-hoc per offered graph.",
                distinct_context_graphs=sum(len(v["graphs"]) for v in groups.values()),admitted_graph_instances=instances,hidden_checks=total,
                groups=groups,references=receipts)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--records",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--check",action="store_true");a=p.parse_args()
    res=run(a.records)
    if a.check:assert json.loads(json.dumps(res))==read(a.out)
    else:write(a.out,res)
    print(res["admitted_graph_instances"],"admitted instances;",res["hidden_checks"],"independent numerical checks.")
