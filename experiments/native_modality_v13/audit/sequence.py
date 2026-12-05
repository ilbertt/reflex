"""Independently verify acquired final compositions and total versus marginal sequence cost."""
import argparse
from collections import Counter
import json
from pathlib import Path
from experiments.native_modality_v10.learn.corpus import make_program
from experiments.native_modality_v11.study.experiment import read,write
from experiments.native_modality_v12.verification.symbolic import solve
from .history import expand

TARGET={"P":"X Y * X -","Q":"X Y - X *","R":"X Y + X *"}

def run(folder):
    detailed=[];totals={}
    for arm in range(6):
        agg=Counter();phase_metrics={}
        for seq,expression in TARGET.items():
            r=read(folder/f"{seq}.{arm}.json.gz")
            context={};checked=r["check_count"]
            for j,s in enumerate(r["stages"]):
                if arm in (0,5):context.clear()
                selected=s["selected"]
                if selected:
                    context[s["slot"]]=(selected["rows"],0)
                phase=("leaf","leaf","later","repeat","unrelated")[j]
                ctr=phase_metrics.setdefault(phase,Counter())
                ctr["requests"]+=1;ctr["correct"]+=s["checks"]==checked;ctr["questions"]+=s["questions"]
                ctr["primitive_executions"]+=sum(v[0] for v in s["budgets"])
                ctr["active_ms"]+=sum(v[0] for v in s["active_ticks"])/r["cycles_per_ms"]
                ctr["compact_forwards"]+=s["compact_forwards"];ctr["foundation_forwards"]+=s["forwards"];ctr["reuses"]+=s["reused"]
                if j!=2:continue
                proof=None
                if selected:
                    emitted=expand(selected["rows"],context)
                    target=expand(make_program(expression,0,0),{})
                    proof=solve((emitted,),target)
                    if proof["status"]=="unsat":assert s["checks"]==checked
                detailed.append(dict(sequence=seq,mode=arm,selected=selected,correct_all_test_points=s["checks"]==checked,proof=proof))
            agg["leaf_regressions_passed"]+=sum(x==checked for x in r["rechecks"])
        totals[str(arm)]=dict(phases=phase_metrics,**agg)
    return dict(correctness=detailed,measured_costs=totals,scope="All four signed inputs, eager overflow and fixed acquired pure leaves. Recheck of retained source objects is inapplicable to deliberately empty-memory arms.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--lifetime",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--check",action="store_true");a=p.parse_args()
    result=run(a.lifetime)
    if a.check:assert result==read(a.out)
    else:write(a.out,result)
    print([(r["sequence"],r["mode"],(r["proof"] or {}).get("status")) for r in result["correctness"]])
