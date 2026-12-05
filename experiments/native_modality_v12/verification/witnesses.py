"""Challenge the common prediction of the evidence-compatible candidates, then score independently."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import median
import time
from experiments.native_modality_v10.learn.oracle import value
from experiments.native_modality_v11.study.oracle import candidate_answer
from ..study.cohorts import all_cases
from ..study.panel import answer
from .symbolic import alternatives,freeze,key,solve

def load(path):
    with (gzip.open if path.suffix==".gz" else open)(path,"rt") as f:return json.load(f)
def save(path,data):
    if path.suffix==".gz":
        path.write_bytes(gzip.compress(json.dumps(data,sort_keys=True,separators=(",",":")).encode(),mtime=0))
    else:path.write_text(json.dumps(data,sort_keys=True,indent=2)+"\n")

def compatible(rows,questions,callee):
    return all(tuple(q["answer"])==candidate_answer(rows,q["probe"],callee) for q in questions)

def witness(tx,callee):
    seed=key(tx["selected"]["rows"])
    pool=freeze([seed]+[c["rows"] for c in tx["candidates"].values() if compatible(c["rows"],tx["questions"],callee)])
    # Nonempty typed candidates and exact (status,value) feedback are prerequisites to commitment.
    assert compatible(seed,tx["questions"],callee)
    attempts=[]
    for operation,other in alternatives(seed,callee):
        if other in pool or not compatible(other,tx["questions"],callee):continue
        finding=solve(pool,other,key(callee))
        attempts.append(dict(operation=operation,other=other,**finding))
        if finding["status"]=="sat" or len(attempts)>=8:break
    return dict(survivors=len(pool),attempts=attempts)
def score_challenge(scope,case,seed):
    if scope["attempts"] and scope["attempts"][-1]["status"]=="sat":
        found=scope["attempts"][-1];point=found["point"]
        expected=answer(case,*point)
        return dict(point=point,expected=expected,refuted=expected!=found["common"],
                    alternative_correct_on_point=expected==found["alternative"])
    return None

def execute(root,out,modes):
    records=[];times=[]
    for mode in modes:
        for c in all_cases():
            src=load(root/str(mode)/(c["id"]+".json.gz"))
            tx=src["tx"]
            if not tx["selected"]:continue
            seed=key(tx["selected"]["rows"]);callee=c["prior_slot0"]
            start=time.monotonic_ns()
            certificate=solve((seed,),key(c["rows"]),key(callee))
            if certificate["status"]=="sat":
                assert certificate["alternative"]==answer(c,*certificate["point"])
            checked=bool(src["score"]["exact"])
            if certificate["status"]=="unsat":assert checked
            cert_ns=time.monotonic_ns()-start
            data=dict(id=c["id"],cohort=c["cohort"],mode=mode,empirical_correct=checked,proof=certificate)
            if mode in (1,5):
                start=time.monotonic_ns()
                scope=witness(tx,callee)
                elapsed=time.monotonic_ns()-start
                picked=score_challenge(scope,c,seed)
                # Same fixed signed boundary check in every session with no reference-dependent selection.
                probe=(2147483647,1,0,0)
                data.update(scope=scope,symbolic=picked,fixed_refuted=value(seed,*probe,callee)!=answer(c,*probe),
                            above_primary_cap=(len(tx["questions"])==3 and picked is not None))
            else:elapsed=0
            records.append(data);times.append(dict(id=c["id"],mode=mode,proof_ns=cert_ns,challenge_ns=elapsed))
    stats={}
    for cohort in sorted({c["cohort"] for c in all_cases()}):
        for mode in modes:
            subset=[r for r in records if r["cohort"]==cohort and r["mode"]==mode];t=Counter()
            for r in subset:
                t["installs"]+=1;t[r["proof"]["status"]]+=1
                t["empirical_pass_but_counterexample"]+=r["empirical_correct"] and r["proof"]["status"]=="sat"
                if "scope" in r:
                    t["wrong_installs"]+=not r["empirical_correct"]
                    t["mutants_tested"]+=len(r["scope"]["attempts"])
                    t["symbolic_questions"]+=r["symbolic"] is not None
                    t["shared_errors_refuted"]+=bool(r["symbolic"] and r["symbolic"]["refuted"])
                    t["would_exceed_three_answers"]+=r["above_primary_cap"]
                    t["fixed_errors_refuted"]+=r["fixed_refuted"]
            stats[f"{cohort}/{mode}"]=dict(t)
    return records,stats,times

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--records",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--modes",type=int,nargs="+",default=list(range(7)))
    p.add_argument("--check",action="store_true");a=p.parse_args()
    traces,stats,times=execute(a.records,a.out,a.modes);a.out.mkdir(parents=True,exist_ok=True)
    for name,obj in (("witnesses.json.gz",traces),("summary.json",stats)):
        if a.check:assert load(a.out/name)==json.loads(json.dumps(obj)),name
        else:save(a.out/name,obj)
    if not a.check:save(a.out/"timing.json",times)
    print(stats)
