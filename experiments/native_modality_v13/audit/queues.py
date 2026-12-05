"""Rescore exactly the alternatives offered in a real guest queue, holding that queue fixed."""
import argparse
from pathlib import Path
from experiments.native_modality_v11.study.experiment import read,write
from ..guidance.readout import analyze
from ..study.panel import cases
from ..study.verifier import Judge

def run(trace):
    record=read(trace);case=next(c for c in cases() if c["id"]==record["id"])
    result=analyze(record["serial"],Judge(case))
    assert result["queues"] and result["matched_transport_readout"]
    result["held_case"]=case["id"]
    result["held_utility"]=result.pop("historical_utility")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--trace",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--check",action="store_true");a=p.parse_args()
    res=run(a.trace)
    if a.check:assert res==read(a.out)
    else:write(a.out,res)
    print({k:v for k,v in res.items() if k!="decisions"})
