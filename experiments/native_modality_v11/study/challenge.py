"""Run the supplementary numerical confirmation challenge in the actual disconnected guest."""
import argparse
from pathlib import Path
from .experiment import write
from .guest import transaction,select
from .oracle import Judge,target_answer,candidate_answer
from ..bench.panel import cases
from ..machine.transport import Terminal

class Challenge:
    def __init__(self,terminal,case):
        self.terminal=terminal
        self.case=case
        self.probes=[]
        self.extra=None

    def request(self,command):
        lines=self.terminal.request(command)
        if select(lines,"READY") and self.extra is None and len(self.probes)<3:
            q=(-3,5,11,-7,0,0)
            if q in self.probes:q=(4,-2,7,-5,2,-3)
            reply=target_answer(self.case,q)
            self.extra=dict(probe=q,answer=reply)
            command="/constraint "+" ".join(map(str,q))+" "+("overflow" if reply[0] else str(reply[1]))
            # Keep all emitted candidate rows available to the transport observer.
            lines=[s for s in lines if not s.startswith(("DONE ","READY "))]+self.terminal.request(command)
        self.probes.extend(tuple(v[1:]) for v in select(lines,"QUESTION"))
        return lines

class GuestReview:
    def __init__(self,terminal):
        self.terminal=terminal
        self.review_probe=None

    def request(self,command):
        lines=self.terminal.request(command)
        if any(s.startswith("REVIEW_PROBE ") for s in lines):
            self.review_probe=select(lines,"QUESTION")[0][1:]
        return lines

def run(image,out,start,step,internal=False):
    out.mkdir(parents=True,exist_ok=True)
    with Terminal(image) as term:
        for case in cases()[start::step]:
            term.request("/reset");prior=case.get("prior_slot0")
            if prior:
                seed=transaction(term,"Square x.",lambda q:candidate_answer(prior,q))
                assert seed["selected"] and all(candidate_answer(seed["selected"]["rows"],q)==candidate_answer(prior,q) for q in Judge(case).probes)
                term.request("/use 1")
            index=len(term.transcript)
            if internal:
                assert select(term.request("/review 1"),"DONE")[0][0]==0
            control=GuestReview(term) if internal else Challenge(term,case)
            result=transaction(control,case["prompt"],lambda q:target_answer(case,q))
            chosen=result["selected"]
            correct=Judge(case).assess(chosen["rows"])["exact"] if chosen else case["ambiguous"]
            if internal:
                extra=next((q for q in result["questions"] if q["probe"]==control.review_probe),None)
                if extra is not None:result["questions"].remove(extra)
            else:extra=control.extra
            count=len(result["questions"])+int(extra is not None)
            assert count<=3
            data=dict(id=case["id"],exact=correct,committed=bool(chosen),questions=count,extra=extra,transaction=result,transcript=term.transcript[index:])
            write(out/(case["id"]+".json.gz"),data)
            print(case["id"],correct,bool(chosen),count,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    p.add_argument("--start",type=int,default=0);p.add_argument("--step",type=int,default=1)
    p.add_argument("--internal",action="store_true")
    a=p.parse_args();run(a.image,a.out,a.start,a.step,a.internal)
