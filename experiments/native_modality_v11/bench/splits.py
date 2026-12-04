"""Audit wording, operand order, literal parameters and callee context against released support."""
import argparse
import gzip
import json
from pathlib import Path
from .panel import cases
from ..study.oracle import Judge

def read(path):
    with (gzip.open if path.suffix==".gz" else open)(path,"rt") as f:
        return json.load(f)

def shape(rows):
    # Retain row order, opcode, edges and identity of repeated literal parameters.
    literals={}
    result=[]
    for op,a,b,c in rows or ():
        if op==5:
            a=literals.setdefault(a,len(literals))
        result.append((op,a,b,c))
    return tuple(result)

def audit(root):
    pools={}
    primary=read(root/"learn/corpus.json.gz")
    link=read(root/"learn/link/corpus.json.gz")
    for split in ("train","dev"):
        pools[split]=primary[split]+link[split]
    pools["previous_evaluations"]=read(root/"learn/held.json")+read(root/"learn/secondary-panel.json")+link["held"]
    rows=[]
    for case in cases():
        judge=Judge(case)
        if not case["ambiguous"]:
            verdict=judge.assess(case["rows"])
            assert verdict["exact"],(case["id"],verdict)
        row=dict(id=case["id"],group=case["group"],author=case["author"],
                 registered_composition=case["held_composition"],oracle_checks=0 if case["ambiguous"] else verdict["probes"])
        for split,support in pools.items():
            same=[s for s in support if shape(s["rows"])==shape(case["rows"])]
            row[split]=dict(exact_wording=any(s["prompt"].casefold()==case["prompt"].casefold() for s in support),
                            parameterized_graph_matches=len(same),
                            same_graph_and_callee=sum(shape(s.get("prior_slot0"))==shape(case.get("prior_slot0")) for s in same),
                            groups=sorted({s["group"] for s in same}))
        assert not row["train"]["exact_wording"] and not row["dev"]["exact_wording"]
        rows.append(row)
    return dict(support_counts={k:len(v) for k,v in pools.items()},rows=rows,
                unseen_graph=sum(not r["train"]["parameterized_graph_matches"] for r in rows),
                new_wordings=sum(not any(r[k]["exact_wording"] for k in pools) for r in rows))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v10",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args();d=audit(a.v10);a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print({k:v for k,v in d.items() if k!="rows"})
