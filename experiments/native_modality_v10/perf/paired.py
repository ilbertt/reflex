"""Alternate the unrolled and original cold kernels, warming both images before timed requests."""
import argparse
import json
from pathlib import Path
import statistics
import time
from experiments.native_modality_v9.guest.transport import Terminal
from .bench import TRACE,_ints,from_stage

def run(base,block):
    trials=[]
    for pair in range(3):
        for label,image in ((("v9",base),("rowblock",block)) if pair%2==0 else (("rowblock",block),("v9",base))):
            with Terminal(image,timeout=120) as dev:
                dev.request("/one Hello.")
                for j,prompt in enumerate((TRACE[0],TRACE[3])):
                    dev.request("/reset")
                    start=time.perf_counter_ns()
                    r=dev.request("/one "+prompt)
                    wall=time.perf_counter_ns()-start
                    ticks=from_stage(dev.stage(30));dig=from_stage(dev.stage(31))
                    assert ticks[8]==0
                    trials.append(dict(pair=pair,index=j,mode=label,prompt=prompt,rows=_ints(r,"ROW"),
                                       complete_digests=dig,calibrated_tsc_per_ms=dev.cycles_per_ms,counters=ticks,
                                       prefill_ms=ticks[0]/dev.cycles_per_ms,serial_ms=wall/1e6))
            print(pair,label,round(trials[-1]["prefill_ms"],2),flush=True)
    deltas=[]
    for i in range(3):
        for j in range(2):
            orig,alt=[next(t for t in trials if t["pair"]==i and t["index"]==j and t["mode"]==m) for m in ("v9","rowblock")]
            assert orig["complete_digests"]==alt["complete_digests"] and orig["rows"]==alt["rows"]
            deltas.append(1-alt["prefill_ms"]/orig["prefill_ms"])
    return dict(records=trials,paired_prefill_fraction_reduction=deltas,median_fraction_reduction=statistics.median(deltas),
                faster_pairs=sum(v>0 for v in deltas),pairs=len(deltas))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("cold","block","out"):p.add_argument("--"+name,required=True,type=Path)
    a=p.parse_args();r=run(a.cold,a.block);a.out.write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
    print({k:v for k,v in r.items() if k!="records"})
