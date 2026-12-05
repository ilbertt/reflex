"""Measure resident inference/verification and repeated native calls to a learned composition."""
import argparse
import json
from pathlib import Path
import statistics
import time
from .sealed import apply
from .transport import Terminal

def select(rows,tag):return [list(map(int,r.split()[1:])) for r in rows if r.startswith(tag+" ")]
def stats(ns):
    ns=sorted(ns);return {"n":len(ns),"min":ns[0],"median":statistics.median(ns),"p95":ns[(len(ns)*95+99)//100-1],"max":ns[-1]}
def measure(image,out):
    with Terminal(image) as t:
        apply(t,Path(__file__).with_name("sealed-composition.json"))
        start=list(t.transcript);guest_us=[];host_us=[]
        first=select(t.request("/memory"),"DONE")[0][4]
        for j in range(65):
            x=j-29;y=j%7-3
            begin=time.monotonic_ns();rows=t.request(f"/run {x} {y}");wall=(time.monotonic_ns()-begin)/1000
            result=select(rows,"RESULT")[0];assert result[0]==0 and result[3]==(x*y)**2 and result[-1]==first
            if j:host_us.append(wall);guest_us.append(select(rows,"EXEC")[0][0]*1000/t.cycles_per_ms)
        scan=[e["line"] for e in start]
        result={"function":"square of product, generated native CALL graph","boot_ms":t.boot_ns/1e6,
                "guest_runtime_us":stats(guest_us),"host_transaction_us":stats(host_us),"inference_during_65_calls":0,
                "prior_session_foundation_calls":first,"calibrated_tsc_per_ms":t.cycles_per_ms,
                "constructor_ticks":select(scan,"GEN_TICKS"),"head_ticks":select(scan,"HEAD_TICKS"),
                "final_work":select(scan,"FINAL_WORK"),"final_trial_ticks":select(scan,"FINAL_TRIAL_TICKS"),
                "transcript":t.transcript}
        out.write_text(json.dumps(result,indent=2)+"\n")
        print(result["guest_runtime_us"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--image",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args();measure(a.image,a.out)
