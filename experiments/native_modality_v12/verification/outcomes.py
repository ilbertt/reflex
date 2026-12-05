"""Materialize every accepted graph's hidden and user-requested outputs after guest evaluation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from experiments.native_modality_v10.learn.oracle import value
from experiments.native_modality_v11.study.oracle import candidate_answer
from ..study.cohorts import all_cases
from ..study.verifier import Judge
from ..study.panel import answer
from .witnesses import load,save

def scalar_answer(rows,q,callee):
    status,v=candidate_answer(rows,q,callee)
    if status not in (0,6):raise ValueError("unexecutable accepted graph")
    return v if status==0 else None

def behavior(c,judge,rows):
    errors=Counter();observed=[];long=[];checks=0
    for (kind,q),expected in zip(judge.visits,judge.gold,strict=True):
        o=scalar_answer(rows,q,c["prior_slot0"]);observed.append(o);checks+=1
        if ((6,0) if o is None else (0,o))!=expected:errors[kind]+=1
    for seq in judge.seqs:
        left=right=0;last=ref_last=-5;outputs=[]
        for x in seq:
            a=answer(c,x,-3,right if c["fold"] else 0,ref_last)
            b=value(rows,x,-3,left if c["fold"] else 0,last,c["prior_slot0"])
            outputs.append([a,b]);checks+=1
            if a!=b:errors["long-fold" if c["fold"] else "long-state"]+=1
            if c["fold"]:
                if a is None or b is None:break
                right,left=a,b
            else:
                if a is not None:ref_last=a
                if b is not None:last=b
        if not seq and c["fold"]:checks+=1
        long.append(outputs)
    return dict(rows=rows,outputs=observed,sequences=long,checks=checks,errors=dict(errors))

def build(root):
    groups={};references={};n=0;checks=0
    for c in all_cases():
        judge=Judge(c)
        group=groups.setdefault(c["group"],dict(points=judge.visits,gold=judge.gold,sequences=judge.seqs,graphs={}))
        for mode in range(7):
            rec=load(root/str(mode)/(c["id"]+".json.gz"))
            tx=rec["tx"];questions=[q["probe"] for q in tx["questions"]];indices=[]
            for i,can in tx["candidates"].items():
                rows=can["rows"];ident=hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest()
                if not c["ambiguous"] and ident not in group["graphs"]:
                    group["graphs"][ident]=behavior(c,judge,rows)
                stats=rec["candidate_scores"][i]
                stored=group["graphs"].get(ident)
                if stored:
                    assert (stats["errors"],stats["test_count"],stats["exact"])==(stored["errors"],stored["checks"],not stored["errors"])
                else:assert stats["test_count"]==0 and not stats["exact"]
                n+=1;checks+=stats["test_count"]
                indices.append(dict(index=int(i),graph=ident,source=can["source"],rank=can["rank"],
                                    replies_this_graph_would_give=[scalar_answer(rows,q,c["prior_slot0"]) for q in questions]))
            references[f"{mode}/{c['id']}"]=dict(questions=questions,candidates=indices)
    return dict(encoding="null=checked overflow. Sequence entries are [expected,observed]. Empty-fold identity is zero. Offline comparisons may include questions preceding a candidate's generation.",
                distinct_scored_graph_contexts=sum(len(v["graphs"]) for v in groups.values()),admitted_graph_instances=n,
                counted_hidden_checks=checks,groups=groups,references=references)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--records",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--check",action="store_true");a=p.parse_args()
    result=build(a.records)
    if a.check:assert json.loads(json.dumps(result))==load(a.out)
    else:save(a.out,result)
    print("Independently replayed",result["counted_hidden_checks"],"checks over",result["admitted_graph_instances"],"graph instances.")
