"""Re-execute experiment-selected witness points on installed, isolated guest code."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from experiments.native_modality_v11.study.guest import transaction,select
from experiments.native_modality_v11.study.oracle import candidate_answer
from ..machine.transport import Terminal
from ..study.cohorts import all_cases
from ..study.panel import answer
from ..study.verifier import wanted
from .witnesses import load,save

def batch(root,image,cases):
    byid={c["id"]:c for c in all_cases()}
    output=[]
    with Terminal(image) as t:
        for record in cases:
            c=byid[record["id"]];mode=record["mode"];gold=load(root/str(mode)/(c["id"]+".json.gz"))
            t.request("/reset");callee=c["prior_slot0"]
            if callee:
                assert transaction(t,"Square x.",lambda q:candidate_answer(callee,q))["selected"]
                t.request("/use 1")
            assert select(t.request(f"/discover {mode}"),"DONE")[0][0]==0
            tx=transaction(t,c["prompt"],lambda q:wanted(c,q))
            assert tx["selected"]==gold["tx"]["selected"],(mode,c["id"])
            start=select(t.request("/inspect"),"STATE");points=[]
            if record["proof"]["status"]=="sat":points.append(("exact_comparison",record["proof"]["point"]))
            if s:=record.get("symbolic"):points.append(("blind_consensus_challenge",s["point"]))
            for name,q in points:
                lines=t.request("/probe "+" ".join(map(str,q)))
                probe=select(lines,"PROBE_RESULT")
                assert len(probe)==1 and probe[0][2:6]==q
                status,result=probe[0][-2:];actual=result if status==0 else None
                assert status in (0,6)
                expected=candidate_answer(tx["selected"]["rows"],(*q,0,0),callee)
                assert (status,result)==expected,(mode,c["id"],q,probe)
                correct=answer(c,*q)
                if name=="exact_comparison":assert actual!=correct
                output.append(dict(mode=mode,id=c["id"],purpose=name,point=q,expected=correct,
                                   protected_receipt=probe[0],source=tx["selected"]["source"],rank=tx["selected"]["rank"]))
            assert start==select(t.request("/inspect"),"STATE")
    return output

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("records","verification","image","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--check-against",type=Path);p.add_argument("--jobs",type=int,choices=(1,2,3),default=2)
    a=p.parse_args()
    cases=[r for r in load(a.verification/"witnesses.json.gz") if r["proof"]["status"]=="sat" or r.get("symbolic")]
    with ThreadPoolExecutor(max_workers=a.jobs) as workers:
        todo=[workers.submit(batch,a.records,a.image,cases[j::a.jobs]) for j in range(a.jobs)]
        output=sorted((r for job in todo for r in job.result()),key=lambda r:(r["mode"],r["id"],r["purpose"]))
    save(a.out,output)
    if a.check_against:assert output==load(a.check_against)
    print("Individually verified",len(output),"isolated numerical witness invocations")
