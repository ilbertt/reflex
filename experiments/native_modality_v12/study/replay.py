"""Compare complete independently reproduced held records and programs while retaining both timing samples."""
import argparse
from pathlib import Path
from experiments.native_modality_v11.study.experiment import read
from .cohorts import all_cases

TIMING_LINES={"EXEC","TOTAL","TIMING","PROFILE","GEN_TICKS","CUMULATIVE_TRIAL_TICKS","TRIAL_TICKS","MODEL_TICKS","FINAL_TRIAL_TICKS"}
def normalize(o):
    if isinstance(o,(list,tuple)):return [normalize(v) for v in o]
    if not isinstance(o,dict):return o
    result={}
    for k,v in o.items():
        if k in ("seconds","tsc_per_ms","generation_s","times"):continue
        if k in ("serial","extra_serial"):
            result[k]=[(e["direction"],e["line"]) for e in v if e["line"].split()[0] not in TIMING_LINES and not e["line"].split()[0].endswith("_TICKS")]
        else:result[str(k)]=normalize(v)
    return result

def remove_new_telemetry(data):
    for k in ("serial","extra_serial"):
        data[k]=[event for event in data[k] if event[1].split()[0]!="FINAL_WORK"]
    return data

def compare(prior,fresh,modes,pretelemetry=False):
    n=0
    for m in modes:
        for c in all_cases():
            name=c["id"]+".json.gz"
            a=normalize(read(prior/str(m)/name));b=normalize(read(fresh/str(m)/name))
            if pretelemetry:a,b=remove_new_telemetry(a),remove_new_telemetry(b)
            for k in a:
                if a[k]!=b.get(k):raise AssertionError((m,c["id"],k))
            assert set(a)==set(b)
            n+=1
    print(f"Matched {n} complete held records across {len(modes)} policies")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior",type=Path,required=True);p.add_argument("--fresh",type=Path,required=True)
    p.add_argument("--modes",default="0,1,2,3,4,5,6");p.add_argument("--pretelemetry",action="store_true");a=p.parse_args()
    compare(a.prior,a.fresh,[int(v) for v in a.modes.split(",")],a.pretelemetry)
