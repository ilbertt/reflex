"""Numerically verify all protected indexed trials and action option graphs on one full search replay."""
import argparse
from pathlib import Path
from experiments.native_modality_v11.study.experiment import read,write
from experiments.native_modality_v11.study.guest import select
from experiments.native_modality_v11.study.oracle import candidate_answer
from experiments.native_modality_v10.learn.oracle import typed
from .guest import command,run_case
from .verifier import Judge
from .panel import cases
from ..machine.transport import Terminal

class Traced:
    def __init__(self,t):self.t=t
    def __getattr__(self,key):return getattr(self.t,key)
    def request(self,s):
        resp=self.t.request(s)
        if s=="/reset":command(self.t,"/trace 1")
        return resp

def validate(record):
    c=cases()[0];ls=[e["line"] for e in record["serial"] if e["direction"]=="guest"]
    cand=record["tx"]["candidates"];costs=select(ls,"TRIAL_TICKS");trials=select(ls,"TRIAL")
    valid=0;quota_stops=0
    for row,ticks in zip(trials,costs,strict=True):
        idx,*q,rc,val,status=row
        assert len(q)==6 and len(ticks)==1 and ticks[0]>=0
        if status:
            quota_stops+=1
            continue
        assert candidate_answer(cand[str(idx)]["rows"],q,c["prior_slot0"])==(rc,val)
        valid+=1
    options=0
    for i,line in enumerate(ls):
        if line.startswith("ACTION_OPTION "):
            n=int(line.split()[-1]);rs=select(ls[i+1:i+1+n],"OPTION_ROW")
            assert len(rs)==n and n and typed(rs,c["prior_slot0"])
            options+=1
    return dict(complete_protected_probes=valid,incomplete_probes=quota_stops,typed_options=options,
                actions=len(select(ls,"SEARCH_ACTION")))
def main(image,out,check=False):
    f=out/"trace-C.json.gz"
    c=cases()[0]
    if not check:
        with Terminal(image) as t:
            row=run_case(Traced(t),c,"C","exec",Judge(c))
        write(f,row)
    r=read(f);prior=read(out/"exec-C"/(c["id"]+".json.gz"))
    for k in ("waves","questions","candidates","selected"):
        assert r["tx"][k]==prior["tx"][k],k
    result=validate(r)
    if check:assert result==read(out/"trace-summary.json")
    else:write(out/"trace-summary.json",result)
    print(result)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--image",type=Path);p.add_argument("--check",action="store_true");a=p.parse_args()
    main(a.image,a.out,a.check)
