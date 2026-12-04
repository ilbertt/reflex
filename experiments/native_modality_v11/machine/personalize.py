"""One resident neural workspace, a corrected preference and an unrelated multiplication task."""
import argparse
import json
from pathlib import Path
from .transport import Terminal
from .verify import records

POINTS=[(0,0),(9,2),(-7,1),(4,-3),(10,10),(-13,-2),(0,17),(-21,0),(3,7)]

def response(probe,fn):
    _,x,y,acc,last,kind,nxt=probe
    value=fn(x,y,acc,last)
    if kind and -(1<<31)<=value<(1<<31):
        value=fn(nxt,y,value if kind==1 else acc,value if kind==2 else last)
    return str(value) if -(1<<31)<=value<(1<<31) else "overflow"

def run(image,out,preference):
    evidence={}
    with Terminal(image) as guest:
        def resolve(rows,fn):
            q=[]
            while questions:=records(rows,"QUESTION"):
                q.append(questions[0])
                assert len(q)<=3
                rows=guest.request("/answer "+response(q[-1],fn))
            assert records(rows,"READY"),rows
            return q
        def confirm():
            rows=guest.request("/confirm")
            assert records(rows,"INSTALL"),rows
            return records(rows,"INSTALL")[0]
        def predictions():
            return [records(guest.request(f"/run {x} {y}"),"RESULT")[0][3] for x,y in POINTS]
        try:
            sum_fn=lambda x,y,a,l:x+y
            intended=(lambda x,y,a,l:y-x) if preference=="difference" else (lambda x,y,a,l:x*y)
            product=lambda x,y,a,l:x*y
            key="My two counters have been read. Compute the summary I use."
            q=resolve(guest.request(key),sum_fn)
            original=confirm()
            base=predictions()
            guest.request("/use 1")
            resolve(guest.request("Multiply x by y."),product)
            confirm()
            control_before=predictions()
            guest.request("/use 0")
            assert records(guest.request(key),"REUSE")
            corrected=guest.request("/correct 0 "+response(q[0],intended))
            assert records(corrected,"INVALIDATED"),corrected
            assert records(guest.request("/run 3 7"),"DONE")[0][0]==4
            if records(corrected,"ABSTAIN"):
                assert not records(corrected,"INSTALL")
                assert records(guest.request("/confirm"),"DONE")[0][0]!=0
                guest.request("/use 1")
                control_after=predictions()
                assert control_before==control_after==[x*y for x,y in POINTS]
                evidence.update({"outcome":"safe_abstention","intended":preference,"new_intent_correct_before":
                                 sum(v==intended(x,y,0,0) for v,(x,y) in zip(base,POINTS)),
                                 "new_intent_correct_after":0,"new_task_coverage_after":0,
                                 "unrelated_correct_before":len(POINTS),"unrelated_correct_after":len(POINTS),
                                 "denominator":len(POINTS),"correction":response(q[0],intended),"passed":True})
                print("Corrected object invalidated; no compatible revision",preference,flush=True)
                return
            extra=resolve(corrected,intended)
            revision=confirm()
            new=predictions()
            reused=guest.request(key)
            assert records(reused,"REUSE") and not records(reused,"GENERATE")
            guest.request("/use 1")
            control_after=predictions()
            evidence.update({"outcome":"confirmed_revision","intended":preference,"original_install":original,"corrected_install":revision,"original_questions":q,
                             "correction_additional_questions":extra,"points":POINTS,"before":base,"after":new,
                             "new_intent_correct_before":sum(v==intended(x,y,0,0) for (x,y),v in zip(POINTS,base)),
                             "new_intent_correct_after":sum(v==intended(x,y,0,0) for (x,y),v in zip(POINTS,new)),
                             "unrelated_correct_before":sum(v==x*y for (x,y),v in zip(POINTS,control_before)),
                             "unrelated_correct_after":sum(v==x*y for (x,y),v in zip(POINTS,control_after)),
                             "denominator":len(POINTS),"confirmed_reuse":records(reused,"REUSE")[0]})
            assert base==[x+y for x,y in POINTS] and new==[intended(x,y,0,0) for x,y in POINTS]
            assert control_before==control_after==[x*y for x,y in POINTS]
            evidence["passed"]=True
        finally:
            evidence.update({"transcript":guest.transcript,"cycles_per_ms":guest.cycles_per_ms})
            out.write_text(json.dumps(evidence,indent=2)+"\n")
    print({k:v for k,v in evidence.items() if isinstance(v,int)},flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--preference",choices=["difference","product"],default="difference")
    a=p.parse_args();run(a.image,a.out,a.preference)
