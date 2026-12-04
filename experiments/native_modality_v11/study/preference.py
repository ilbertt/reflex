"""Measure corrected verified state in two fresh real guest workspaces with a shared ambiguous wording."""
import argparse
import json
from pathlib import Path
from .experiment import read,write
from .guest import transaction,select
from .diagnostics import GRID
from .oracle import Judge,candidate_answer
from ..bench.panel import cases
from ..machine.transport import Terminal

def scenario(image,out,replay=False):
    held={c["id"]:c for c in cases()};rows=read(out/"comparisons.json.gz")
    for row in rows:
        case=held[row["id"]];callee=case.get("prior_slot0")
        if case["ambiguous"] or callee:continue
        pool=row["initial"];a=pool[0]["rows"]
        found=next(((c["rows"],q) for c in pool[1:] for q in GRID if q[4]==0 and
                    candidate_answer(a,q)!=candidate_answer(c["rows"],q)),None)
        if found:break
    else:raise ValueError("two distinguishable in-scope preferences required")
    b,witness=found;details=[];checks=Judge(case).probes
    square=[[1,0,0,0],[1,0,0,0],[8,0,1,0]]
    def equivalent(p,r):return p is not None and all(candidate_answer(p,v)==candidate_answer(r,v) for v in checks)
    for wanted,switched in [(a,b),(b,a)]:
        with Terminal(image) as t:
            t.request("/use 1")
            sentinel=transaction(t,"Square x.",lambda q:candidate_answer(square,q))
            assert equivalent(sentinel["selected"]["rows"],square)
            initial_state=select(t.request("/run -7 0"),"STATE")[0]
            assert initial_state[2]==49
            t.request("/use 0")
            first=transaction(t,case["prompt"],lambda q:candidate_answer(wanted,q))
            chosen=first["selected"];entry=dict(first_ready=bool(chosen),first_questions=first["questions"],first_exact=equivalent(chosen["rows"] if chosen else None,wanted))
            if chosen:
                assert select(t.request(case["prompt"]),"REUSE")
                # Correct one old answer if the newly stated preference disagrees there.
                # Otherwise add a numerical constraint on a distinct scalar observation.
                idx=next((i for i,q in enumerate(first["questions"]) if candidate_answer(switched,q["probe"])!=tuple(q["answer"])),None)
                changed=first["questions"][idx]["probe"] if idx is not None else witness
                value=candidate_answer(switched,changed);label="overflow" if value[0] else str(value[1])
                command=f"/correct {idx} {label}" if idx is not None else "/constraint "+" ".join(map(str,changed))+" "+label
                lines=t.request(command)
                entry["contradiction_command"]=command
                entry["invalidated"]=bool(select(lines,"INVALIDATED"))
                if not select(lines,"QUESTION") and not select(lines,"READY") and not select(lines,"ABSTAIN"):
                    entry["rejected"]=select(lines,"DONE")[0][0]
                else:
                    second=transaction(t,None,lambda q:candidate_answer(switched,q),lines)
                    p=second["selected"]
                    entry.update(corrected_questions=second["questions"],corrected_ready=bool(p),corrected_exact=equivalent(p["rows"] if p else None,switched))
                    if p:entry["corrected_hit"]=bool(select(t.request(case["prompt"]),"REUSE"))
                    else:entry["rejected_old_object"]=select(t.request("/run 3 2"),"RESULT")[0][0]!=0
            t.request("/use 1")
            current_state=select(t.request("/inspect"),"STATE")[1]
            assert current_state==initial_state
            assert select(t.request("/run -8 0"),"RESULT")[0][3]==64
            entry.update(sentinel_after=current_state,sentinel_before=initial_state,sentinel_followup=64,transcript=t.transcript)
            details.append(entry)
    result=dict(id=case["id"],profiles=details)
    if replay:
        old=read(out/"guest-preferences.json.gz")
        assert old["id"]==result["id"]
        for a,b in zip(json.loads(json.dumps(details)),old["profiles"],strict=True):
            assert {k:v for k,v in a.items() if k!="transcript"}=={k:v for k,v in b.items() if k!="transcript"}
    else:write(out/"guest-preferences.json.gz",result)
    print([{k:v for k,v in d.items() if k not in ("transcript","first_questions","corrected_questions")} for d in details],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--image",type=Path,required=True)
    p.add_argument("--replay",action="store_true")
    a=p.parse_args();scenario(a.image,a.out,a.replay)
