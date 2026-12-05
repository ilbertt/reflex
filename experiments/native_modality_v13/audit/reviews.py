"""Check the evidence for every claimed consensus challenge against actual surviving graphs."""
import argparse
from collections import Counter
import json
from pathlib import Path
from experiments.native_modality_v11.study.experiment import read,write
from experiments.native_modality_v11.study.oracle import candidate_answer
from ..study.panel import cases
from ..study.verifier import wanted

def verify(raw,c):
    tx=raw.get("tx")
    if not tx:return []
    candidates=tx["candidates"];events=raw["serial"];supplied=[];current=None;survivors=[];pending=None;records=[]
    callee=c["prior_slot0"]
    for ix,event in enumerate(events):
        line=event["line"];fields=line.split()
        if event["direction"]=="human":
            if line.startswith("/answer "):
                val=fields[1];r=(6,0) if val=="overflow" else (0,int(val))
                assert current is not None
                supplied.append((current,r));current=None
            continue
        if not fields:continue
        tag=fields[0]
        if tag=="SURVIVORS":survivors=fields[1:]
        if tag=="COUNTERFACT":
            base,n,method,node,other,probe_idx,st,v,altst,altv,labels,count=map(int,fields[1:])
            assert n==len(survivors) and str(base) in survivors and labels==len(supplied)
            alt=[]
            for e in events[ix+1:ix+1+count]:
                assert e["direction"]=="guest" and e["line"].startswith("COUNTERFACT_ROW ")
                alt.append(list(map(int,e["line"].split()[1:])))
            assert len(alt)==count
            assert all(candidate_answer(alt,q,callee)==ans for q,ans in supplied)
            pending=dict(method=method,base=base,n=n,alt=alt,prior_labels=labels,common=(st,v),different=(altst,altv),asked=False)
            records.append(pending)
        if tag=="QUESTION":
            current=tuple(map(int,fields[2:]))
            if pending is None:continue
            outcomes={candidate_answer(candidates[i]["rows"],current,callee) for i in survivors}
            alt= candidate_answer(pending["alt"],current,callee)
            assert outcomes=={pending["common"]} and alt==pending["different"] and alt!=pending["common"]
            result=wanted(c,current)
            if result is not None:result=tuple(result)
            pending.update(asked=True,inputs=current,expected=result,refuted=result is not None and result!=pending["common"],
                           answered_by_alternative=alt==result,all_old_fail_on_hidden=all(not raw["candidate_scores"][i]["exact"] for i in survivors))
            pending=None
    return records

def run(root):
    details=[];stats={}
    for d in sorted(root.iterdir()):
        if not d.is_dir() or not (d.name.startswith("exec-") or d.name.startswith("wall-")):continue
        for c in cases():
            f=d/(c["id"]+".json.gz")
            if not f.exists():continue
            r=verify(read(f),c);details.append(dict(arm=d.name,id=c["id"],witnesses=r))
            t=stats.setdefault(f"{d.name}/{c['cohort']}",Counter())
            t["requests"]+=1
            for w in r:
                t["witnesses_found"]+=1;t["actually_asked"]+=w["asked"]
                if w["asked"]:
                    t["refuted"]+=w["refuted"];t["answered_by_alternative"]+=w["answered_by_alternative"]
                    t["multiple_survivors"]+=w["n"]>1;t["multiple_refuted"]+=w["n"]>1 and w["refuted"]
    return details,stats
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--records",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--check",action="store_true");a=p.parse_args()
    traces,stats=run(a.records)
    for name,obj in (("challenges.json.gz",traces),("challenges-summary.json",stats)):
        if a.check:assert json.loads(json.dumps(obj))==read(a.out/name)
        else:write(a.out/name,obj)
    print("Independently checked every logged guest consensus challenge.")
