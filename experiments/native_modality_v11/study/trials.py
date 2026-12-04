"""Log each protected candidate call and its measured guest ticks; check all outcomes independently."""
import argparse
from pathlib import Path
from .experiment import read,write
from .guest import transaction,select
from .oracle import target_answer,candidate_answer
from ..machine.transport import Terminal
from ..bench.panel import cases

class BeforeCommit:
    def __init__(self,guest):
        self.guest=guest
        self.start=select(guest.request("/inspect"),"STATE")
    def request(self,command):
        if command=="/confirm":
            assert select(self.guest.request("/inspect"),"STATE")==self.start
        return self.guest.request(command)

def run(image,out,start,step):
    out.mkdir(parents=True,exist_ok=True)
    with Terminal(image) as guest:
        for case in cases()[start::step]:
            guest.request("/reset");guest.request("/trace 0")
            callee=case.get("prior_slot0")
            if callee:
                assert transaction(guest,"Square x.",lambda q:candidate_answer(callee,q))["selected"]
                guest.request("/use 1")
            guest.request("/trace 1")
            check=BeforeCommit(guest)
            offset=len(guest.transcript)
            result=transaction(check,case["prompt"],lambda q:target_answer(case,q))
            if not result["selected"]:
                assert select(guest.request("/inspect"),"STATE")==check.start
            rows=[r["line"] for r in guest.transcript[offset:] if r["direction"]=="guest"]
            trials=select(rows,"TRIAL");cost=select(rows,"TRIAL_TICKS")
            assert len(trials)==len(cost)
            for record,ticks in zip(trials,cost,strict=True):
                i,*fields=record
                assert len(ticks)==1 and ticks[0]>=0
                expected=candidate_answer(result["candidates"][i]["rows"],fields[:6],callee)
                assert fields[6:]==[*expected,0],(case["id"],record,expected)
            path=out/(case["id"]+".json.gz")
            write(path,dict(id=case["id"],candidates=result["candidates"],initial_state=check.start,
                           confirmed=result["selected"],questions=result["questions"],state_preserved_before_commit=True,
                           trials=[[*r,c[0]] for r,c in zip(trials,cost,strict=True)]))
            print(case["id"],len(trials),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    p.add_argument("--start",type=int,default=0);p.add_argument("--step",type=int,default=1)
    a=p.parse_args();run(a.image,a.out,a.start,a.step)
