"""Measure checked signed-record execution and UART round trips on the sealed machine."""
import argparse
import json
from pathlib import Path
import statistics
import time
from .sealed import apply
from .transport import Terminal
from .lifetime import select

def stats(ns):
    ns=sorted(ns);return {"n":len(ns),"min":ns[0],"median":statistics.median(ns),"p95":ns[(len(ns)*95+99)//100-1],"max":ns[-1]}
def measure(image,script,out):
    with Terminal(image) as t:
        apply(t,script);guest_us=[];host_us=[]
        first=select(t.request("/memory"),"DONE")[0][4]
        for j in range(65):
            x=j-29;y=j%7-3
            start=time.monotonic_ns();rows=t.request(f"/run {x} {y}");wall=(time.monotonic_ns()-start)/1000
            result=select(rows,"RESULT")[0];assert result[0]==0 and result[3]==x*y and result[-1]==first
            if j:host_us.append(wall);guest_us.append(select(rows,"EXEC")[0][0]*1000/t.cycles_per_ms)
        out.write_text(json.dumps(dict(function="sum of products reducer called with ACC=0",boot_ms=t.boot_ns/1e6,
            guest_runtime_us=stats(guest_us),host_transaction_us=stats(host_us),inference_during_65_calls=0,
            cycles_per_ms=t.cycles_per_ms,transcript=t.transcript),separators=(",",":"))+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("image","script","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();measure(a.image,a.script,a.out)
