"""Measure request-to-policy wall time, device dispatch and accelerator intervals on fixed probes."""
import argparse
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import time
from unittest.mock import patch
import torch
from . import suite
from .model_net import Policy
from .model_run import generate,guard
from .model_codec import MEMORY

class Timed:
    def __init__(self,w):
        self.w=w;self.dispatch=0.
    def dump(self):return self.w.dump()
    def step(self,p):
        t=time.perf_counter();r=self.w.step(p);self.dispatch+=time.perf_counter()-t
        return r

def benchmark(data):
    out=[]
    panel=suite.cases("test")
    fixed=[next(c for c in panel if c.cohort==k) for k in sorted({c.cohort for c in panel})]
    for folder in sorted((data/"models").glob("*-42")):
        m,cfg=Policy.load(folder/"adapter.safetensors","cuda");arm=cfg["arm"]
        with gzip.open(folder/"records.json.gz","rt") as f:raw=json.load(f)
        original={r["id"]:r["generation"] for r in raw["panels"]["test/primary"]}
        bank=raw["bank"] if arm in MEMORY else {}
        for case in [fixed[0],*fixed]:
            # Warm the binding and CUDA libraries once; retain one trace per preselected cohort.
            env=Timed(suite.setup(case,bank))
            spans=[]
            def wrap(fn):
                def measured(*a,**kw):
                    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                    start.record();result=fn(*a,**kw);end.record();spans.append((start,end));return result
                return measured
            with ExitStack() as stack:
                for name in ("context","recurrent","output"):
                    stack.enter_context(patch.object(m,name,new=wrap(getattr(m,name))))
                if arm=="assembly":stack.enter_context(patch.object(m.spell,"forward",new=wrap(m.spell.forward)))
                stack.enter_context(guard(arm))
                r=generate(m,case.prompt,env,arm)
            torch.cuda.synchronize()
            assert r["packets"]==original[case.key]["packets"] and r["receipts"]==original[case.key]["receipts"]
            entry=dict(model=folder.name,case=case.key,cohort=case.cohort,passes=r["forward_passes"],packets=len(r["packets"]),
                       total_ms=r["seconds"]*1000,device_dispatch_ms=env.dispatch*1000,
                       cuda_model_intervals_ms=sum(a.elapsed_time(b) for a,b in spans),
                       neural_intervals=len(spans))
            if out and (out[-1]["model"],out[-1]["case"])==(folder.name,case.key):out[-1]=entry
            else:out.append(entry)
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);a.out.write_text(json.dumps(benchmark(a.data),indent=2,sort_keys=True)+"\n")
