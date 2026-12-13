"""Post-hoc one-invocation checked scalar equivalence with acquired objects bound by value."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from experiments.native_modality_v10.learn.corpus import make_program
from experiments.native_modality_v11.study.experiment import write
from experiments.native_modality_v12.verification.symbolic import solve
from experiments.native_modality_v13.audit.history import expand
from ..study.guest import read, unpack, jobs, path, MEMORY
from ..study.verifier import value, parse, one, assess
from ..study.panel import answer
from .history import SPECS

def adjudicate(root):
    details=[]
    counts=defaultdict(Counter)
    for budget in ("exec","wall"):
        for spec in jobs(budget):
            record=read(path(root,spec))
            steps,_=unpack(record)
            env={}
            for step in steps:
                stage=step["stage"]
                if spec["study"]=="memory" and MEMORY[spec["arm"]][-1]==0:
                    env.clear()
                if not step["admitted"]:
                    continue
                slot=step["slot"]
                index=one(step["lines"],"INSTALL")[2]
                graph=parse(step["lines"])[index][0]
                env[slot]=(graph,step["after"][slot][2])
                if stage not in ("target","final","transfer"):
                    continue
                name=step["goal"]
                expr,lit=SPECS[name]
                expected=expand(make_program(expr,lit,0),{})
                actual=expand(graph,env)
                proof=solve((actual,),expected) if len(actual)<=16 else dict(status="inlined_length")
                finite=assess(name,graph,env)
                if proof["status"]=="sat":
                    q=proof["point"]
                    assert proof["common"]==value(graph,env,*q)
                    assert proof["alternative"]==answer(name,*q)
                if proof["status"]=="unsat":
                    assert finite["behavioral"]
                group="/".join([budget,spec["arm"],stage])
                t=counts[group]
                t["commits"]+=1
                t[proof["status"]]+=1
                t["finite_pass_disproved"]+=bool(finite["correct"] and proof["status"]=="sat")
                details.append(dict(spec=spec,stage=stage,goal=name,live=graph,expanded=actual,
                                    certificate=proof,empirical=finite["correct"]))
    return dict(counts=dict(counts),decisions=details,
                scope="All x, y, ACC, LAST signed int32 values, eager overflow, fixed saved callees. Does not prove human intent, side effects or sequences.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    res=adjudicate(a.study);write(a.out,res)
    print("Scalar adjudications",len(res["decisions"]))
