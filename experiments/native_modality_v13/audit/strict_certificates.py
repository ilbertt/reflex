"""Adjudicate the separately fitted topology-censored head on the same scalar specifications."""
import argparse
from pathlib import Path
from experiments.native_modality_v11.study.experiment import read,write
from experiments.native_modality_v12.verification.symbolic import solve,key
from ..study.panel import cases,answer
from .bitcount import compare

def run(root):
    receipts=[]
    for budget in ("exec","wall"):
        for c in cases():
            r=read(root/(budget+"-C")/(c["id"]+".json.gz"))
            if not (p:=r.get("tx",{}).get("selected")):continue
            if c["rows"]:proof=solve((key(p["rows"]),),key(c["rows"]),key(c.get("prior_slot0")))
            elif c["group"]=="bit-census":proof=compare(key(p["rows"]))
            else:raise ValueError("unexpected committed nonscalar goal")
            if proof["status"]=="sat":assert proof["alternative"]==answer(c,*proof["point"])
            if proof["status"]=="unsat":assert r["score"]["exact"]
            receipts.append(dict(budget=budget,id=c["id"],cohort=c["cohort"],finite_correct=r["score"]["exact"],proof=proof))
    return receipts
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--records",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--check",action="store_true");a=p.parse_args()
    res=run(a.records)
    if a.check:assert res==read(a.out)
    else:write(a.out,res)
    print("Independently adjudicated",len(res),"supplemental committed programs.")
