"""Measure checked post-restore execution with all neural calls disabled by construction of the commands."""
import argparse
import json
from pathlib import Path
import statistics
import time
from .transport import Terminal, restore
from .verify import select

def run(image,snapshot):
    costs=[];durations=[]
    with Terminal(image) as guest:
        assert select(restore(guest,snapshot.read_bytes()),"RESTORED")
        initial=select(guest.request("/use 1"),"DONE")[0]
        events=len(guest.transcript)
        for i in range(64):
            x=(i-32)*37;y=i%2
            start=time.monotonic_ns()
            response=guest.request(f"/run {x} {y}")
            durations.append((time.monotonic_ns()-start)/1000)
            rc,slot,version,v,n,fold,forwards=select(response,"RESULT")[0]
            assert (rc,slot,v,n,fold,forwards)==(0,1,x*y,1,0,initial[4])
            costs.append(1000*select(response,"EXEC")[0][0]/guest.cycles_per_ms)
        result=select(guest.request("/eval 0"),"CELL_RESULT")[0]
        assert result[2:4]==[0,2450],result
        trace=guest.transcript[events:]
        assert not any(e["line"].startswith(("GENERATE ","ACTION_COUNTS ","MEMORY_POLICY ")) for e in trace)
    return dict(calls=64,cell_result=result,forwards=0,guest_median_us=statistics.median(costs),
                guest_p95_us=sorted(costs)[60],uart_median_us=statistics.median(durations),transcript=trace)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("image","snapshot","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    res=run(a.image,a.snapshot);a.out.write_text(json.dumps(res,indent=2)+"\n")
    print("64 post-restore reducer calls, guest median us",res["guest_median_us"])
