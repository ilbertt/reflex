"""Matched serial edit comparison on 3 fresh PC boots per model. The same human text reaches each guest."""
import argparse
import json
from pathlib import Path
import statistics
import time
from ..demo import numbers
from ..guest.transport import Terminal
from experiments.native_modality_v8.machine.transport import Terminal as Previous

V8_INITIAL="Run interactive jobs immediately and first. Batch remaining jobs for at least 20 ms when interactive work is idle. Override every delay at a maximum age of 80 ms. Wake on arrivals, timers, completions, resource changes and worker failure."
TEXT="Set the maximum wait to 73 ms."


def one(image,older):
    clock=time.perf_counter_ns
    factory=Previous if older else Terminal
    with factory(image) as dev:
        before=dev.request(V8_INITIAL if older else "/fixture 1")
        start=clock()
        lines=dev.request(TEXT)
        elapsed=(clock()-start)/1e6
        timing=numbers(lines,"TIMING")[-1]
        rate=dev.cycles_per_ms
        if older:
            encode,backbone,decode,compile_,commit=(v/rate for v in timing)
            tokens=calls=None
        else:
            c=numbers(lines,"MODEL_PROFILE")[-1]
            encode=(c[0]+c[1])/rate;backbone=c[2]/rate;decode=c[3]/rate
            compile_=timing[1]/rate;commit=timing[2]/rate
            tokens=c[4];calls=len(numbers(lines,"MODEL_PROFILE"))
        action=numbers(lines,"ACTION")
        event=None
        if action and action[-1][-1] in (20,73,80):event=numbers([dev.wait_event(5)],"EVENT")[0]
        result=dict(arm="v8" if older else "v9",boot_ms=dev.boot_ns/1e6,wall_ms=elapsed,
                    tsc_per_ms=rate,encode_ms=encode,neural_ms=backbone,decode_ms=decode,
                    compile_or_transaction_ms=compile_,through_commit_ms=commit,tokens=tokens,calls=calls,
                    human_prompt=TEXT,reply=lines,before=before,callback=event)
        return result


def run(image,old,out):
    rows=[]
    for i in range(3):
        for older in ((True,False) if i%2==0 else (False,True)):
            rows.append(one(old if older else image,older))
    summary={arm:{k:statistics.median(r[k] for r in rows if r["arm"]==arm) for k in
                  ("boot_ms","wall_ms","encode_ms","neural_ms","decode_ms","compile_or_transaction_ms","through_commit_ms")}
              for arm in ("v8","v9")}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(summary=summary,records=rows),indent=2,sort_keys=True)+"\n");print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("image","v8","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.image,a.v8,a.out)
