"""Send only user utterances and requested numerical answers through the disconnected guest serial wire."""
import argparse
from pathlib import Path
import time
from experiments.native_modality_v11.study.guest import transaction,select
from experiments.native_modality_v11.study.oracle import candidate_answer
from experiments.native_modality_v11.study.experiment import read,write
from experiments.native_modality_v11.machine.transport import Terminal as PreviousTerminal
from .cohorts import all_cases
from .verifier import wanted,Judge
from .panel import answer

def run(image,out,mode,start=0,step=1,cohort="all",only=()):
    if mode<2:terminal=PreviousTerminal
    else:
        from ..machine.transport import Terminal as terminal
    dest=out/str(mode);dest.mkdir(exist_ok=True,parents=True)
    with terminal(image) as t:
        for case in [c for c in all_cases() if (not only or c["id"] in only) and (cohort=="all" or c["cohort"]==cohort)][start::step]:
            t.request("/reset");judge=Judge(case);callee=case["prior_slot0"]
            setup=None
            if callee:
                setup=transaction(t,"Square x.",lambda q:candidate_answer(callee,q))
                assert setup["selected"] and all(candidate_answer(setup["selected"]["rows"],q)==candidate_answer(callee,q) for _,q in judge.visits)
                t.request("/use 1")
            origin=len(t.transcript)
            sel=t.request(f"/review {mode}" if mode<2 else f"/discover {mode}");assert select(sel,"DONE")[0][0]==0,sel
            tx=transaction(t,case["prompt"],lambda q:wanted(case,q))
            chosen=tx["selected"];raw=t.transcript[origin:].copy();cpu=[]
            if chosen:
                assert not case["ambiguous"]
                last=0
                for x,y in [(0,0),(-3,6),(3,-1),(3,3),(-(1<<31),1),((1<<31)-1,-1),(7,-2)]:
                    result=t.request(f"/run {x} {y}");v=select(result,"RESULT")[0];st=select(result,"STATE")[0]
                    want=candidate_answer(chosen["rows"],(x,y,0,last,0,0),callee)
                    assert (v[0],v[3] if not v[0] else 0)==want,(case["id"],v,want)
                    expected=answer(case,x,y,0,last)
                    if want[0]==0:last=want[1]
                    assert st[2]==last
                    cpu.append(dict(input=[x,y],output=want,expected=expected,last=last,forwards=v[6]))
                reuse=t.request(case["prompt"]);assert select(reuse,"REUSE") and select(reuse,"DONE")[0][4]==tx["foundation"]
            eq=judge.score(chosen["rows"]) if chosen else None
            scores={str(k):judge.score(r["rows"]) for k,r in tx["candidates"].items()}
            rec=dict(id=case["id"],group=case["group"],cohort=case["cohort"],mode=mode,tx=tx,score=eq,goal=case["category"],
                     setup=setup,candidate_scores=scores,serial=raw,cpu=cpu,extra_serial=t.transcript[origin+len(raw):],
                     tsc_per_ms=t.cycles_per_ms)
            write(dest/(case["id"]+".json.gz"),rec)
            print(case["id"],len(tx["questions"]),len(tx["candidates"]),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("out","image"):p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--mode",type=int,required=True);p.add_argument("--start",type=int,default=0);p.add_argument("--step",type=int,default=1)
    p.add_argument("--cohort",default="all");p.add_argument("--only",action="append",default=[])
    a=p.parse_args();run(a.image,a.out,a.mode,a.start,a.step,a.cohort,a.only)
