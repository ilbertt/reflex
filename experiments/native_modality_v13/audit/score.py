"""Recalculate the per-request strategy oracle, action oracle, and checked scalar certificates."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile
from experiments.native_modality_v11.study.experiment import read,write
from experiments.native_modality_v12.verification.symbolic import solve,key
from ..study.panel import cases,answer
from ..study.verifier import Judge
from .oracle import Branch,simulate

ARMS=("A","B","C","D")

def first_wave(record):
    # Count actual emitted programs before wave 1, including any deduplication at the ABI.
    serial=record.get("serial",[])
    ids=[]
    for e in serial:
        line=e["line"]
        if e["direction"]!="guest":continue
        if line.startswith("GENERATE 1 "):break
        if line.startswith("CANDIDATE "):ids.append(line.split()[1])
    return [record["tx"]["candidates"][i]["rows"] for i in ids[:16]]

def certificates_and_scheduler(root):
    records=[];out={};case_by_id={c["id"]:c for c in cases()}
    for budget in ("exec","wall"):
        for case in cases():
            arms={}
            for arm in ARMS:
                r=read(root/(budget+"-"+arm)/(case["id"]+".json.gz"))
                selected=r.get("tx",{}).get("selected")
                correct=bool(selected and r["score"]["exact"]);proof=None
                if selected and case["rows"]:
                    rows=selected["rows"];p=solve((key(rows),),key(case["rows"]),key(case.get("prior_slot0")))
                    if p["status"]=="sat":assert answer(case,*p["point"])==p["alternative"]
                    if p["status"]=="unsat":assert correct
                    proof=p
                elif selected and case["group"]=="bit-census":
                    from .bitcount import compare
                    proof=compare(key(selected["rows"]))
                    if proof["status"]=="sat":assert proof["alternative"]==answer(case,*proof["point"])
                arms[arm]=dict(committed=bool(selected),correct_finite=correct,certificate=proof,
                    corrected=correct and (proof is None or proof["status"]!="sat"),
                    offered=len(r.get("tx",{}).get("candidates",{})),
                    covered=any(s["exact"] for s in r.get("candidate_scores",{}).values()))
            records.append(dict(budget=budget,id=case["id"],cohort=case["cohort"],arms=arms))
        for cohort in ("primary","transfer"):
            rs=[r for r in records if r["cohort"]==cohort and r["budget"]==budget]
            stats=Counter();certs={arm:Counter() for arm in ARMS}
            for r in rs:
                a=r["arms"]
                stats["requests"]+=1
                stats["any_arm_correct_commit"]+=any(x["corrected"] for x in a.values())
                stats["any_arm_screened_candidate"]+=any(x["covered"] for x in a.values())
                for arm,armrec in a.items():
                    if p:=armrec["certificate"]:certs[arm][p["status"]]+=1
                    certs[arm]["finite_pass_subsequently_disproved"]+=bool(armrec["correct_finite"] and not armrec["corrected"])
                    certs[arm]["corrected_commits"]+=armrec["corrected"]
                stats["best_possible_disposition"]+=any(x["corrected"] or (case_by_id[r["id"]]["ambiguous"] and not x["committed"]) for x in a.values())
            out[budget+"/"+cohort]=dict(stats=stats,certificates=certs)
    return records,out

def branch_report(root):
    raw=[];summary={}
    with tempfile.TemporaryDirectory() as tmp:
        lib=Branch(Path(tmp))
        for c in cases():
            if c["ambiguous"]:continue
            bank=[]
            for arm in ("A","B"):
                r=read(root/("exec-"+arm)/(c["id"]+".json.gz"))
                for p in first_wave(r)[:8]:
                    if p not in bank:bank.append(p)
            if not bank:raise ValueError("no synthetic donor bank")
            judge=Judge(c)
            def got(rows):return judge.score(rows)["exact"]
            specs=lambda *q:answer(c,*q)
            for name,privileged in (("ordered",False),("target_guided",True)):
                result=simulate(lib,bank,c,specs,got,privileged)
                raw.append(dict(id=c["id"],cohort=c["cohort"],policy=name,**result))
                t=summary.setdefault(c["cohort"]+"/"+name,Counter())
                t["tasks"]+=1;t["initially_covered"]+=result["initial_correct"]
                for n,present in result["coverage"].items():t["after_"+n]+=present
                t["accepted"]+=result["accepted"];t["construction_attempts"]+=result["construction_attempts"]
                t["privileged_ranking_observations"]+=result["hidden_ranking_observations"]
    return raw,summary

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--records",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--check",action="store_true");a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    proof,dispatch=certificates_and_scheduler(a.records);raw,branches=branch_report(a.records)
    for name,obj in (("certificates.json.gz",proof),("branches.json.gz",raw),("oracle-summary.json",dict(dispatch=dispatch,branches=branches))):
        if a.check:assert read(a.out/name)==json.loads(json.dumps(obj)),name
        else:write(a.out/name,obj)
    print("Computed independent scalar certificates, policy-selection envelopes, and privileged action-family study.")
