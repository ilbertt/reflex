"""Reissue independently discovered scalar counterexamples to confirmed programs inside the guest."""
import argparse
from pathlib import Path
from experiments.native_modality_v11.study.experiment import read,write
from experiments.native_modality_v11.study.guest import select
from experiments.native_modality_v11.study.oracle import candidate_answer
from ..machine.transport import Terminal
from ..study.guest import configure,command,ARMS,BUDGETS,transaction
from ..study.panel import cases,answer
from ..study.verifier import wanted

def run(root,proof,image):
    byid={c["id"]:c for c in cases()};examples={}
    for r in read(proof):
        if r["budget"]!="exec":continue
        for arm,a in r["arms"].items():
            cert=a["certificate"] or {}
            if cert.get("status")=="sat" and (arm not in examples or a["correct_finite"]):
                examples.setdefault(arm,[]).append((r["id"],cert))
    results=[]
    for arm,records in examples.items():
        for ident,certificate in records:
            case=byid[ident];dep=case.get("prior_slot0")
            with Terminal(image) as t:
                command(t,"/reset")
                if dep:
                    configure(t,1,0,0,0,0)
                    assert transaction(t,"Square x.",lambda q:candidate_answer(dep,q))["selected"]
                    command(t,"/use 1")
                mode,review,control=ARMS[arm]
                configure(t,mode,review,control,*BUDGETS["exec"])
                tx=transaction(t,case["prompt"],lambda q:wanted(case,q))
                actual=read(root/("exec-"+arm)/(ident+".json.gz"))
                assert tx["selected"]==actual["tx"]["selected"]
                before=select(t.request("/inspect"),"STATE")
                q=certificate["point"];receipt=select(t.request("/probe "+" ".join(map(str,q))),"PROBE_RESULT")[0]
                scalar=None if receipt[6]==6 else receipt[7]
                assert receipt[6] in (0,6) and receipt[2:6]==q and scalar==certificate["common"]
                expected=answer(case,*q)
                assert expected==certificate["alternative"] and scalar!=expected and before==select(t.request("/inspect"),"STATE")
                results.append(dict(id=ident,arm=arm,expected=expected,receipt=receipt,selected=tx["selected"]))
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("records","proof","image","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--check-against",type=Path);a=p.parse_args()
    result=run(a.records,a.proof,a.image);write(a.out,result)
    if a.check_against:assert result==read(a.check_against)
    print("Confirmed",len(result),"concrete solver counterexamples on deployed numerical programs.")
