"""Fresh Track A numerical policy determines a one-shot PIT interrupt inside the guest."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from .guest import Guest, build
from .learning.corpus import demo_cases, Law, SEEDS
from .learning.model import Emitter
from .learning.study import reference, write
from .lifecycle.device import LifecycleDevice
from .remote import blocked


def trial(image, folder, wording):
    prompt_pair = demo_cases()
    model = Emitter(folder)
    assert model.mode != "assembly"
    device = LifecycleDevice()
    records = []
    with Guest(image,abi=7) as g:
        desc=g.step([6])
        assert desc == device.step([6])
        catalog = tuple(tuple(desc[i:i+3]) for i in range(2,23,3))
        for phase in ("initial","revision"):
            fixture=prompt_pair[f"{phase}_{wording}"]
            with ExitStack() as guard:
                for name in ("json.dumps","json.loads","subprocess.Popen",
                             "experiments.native_modality_v7.learning.corpus.teacher",
                             "experiments.native_modality_v7.learning.model.cell_targets"):
                    guard.enter_context(patch(name,blocked))
                packets,meta=model(fixture["prompt"],device.program.revision,catalog)
                assert meta["numeric"] and all(type(x) is int for p in packets for x in p)
                receipts=[g.step(p) for p in packets]
                assert receipts==[device.step(p) for p in packets]
                observations=[]
                for cls in (1,2,3):
                    for pending in (0,1):
                        f=(cls,1,3,1,17,7,0,0,1,pending,1)
                        decision=tuple(device.decide(f))
                        before=g.inspect()
                        *accepted, handle=g.observe(f)
                        assert tuple(accepted)==decision
                        irq=None
                        if handle:
                            tag,payload=g.wait_event()
                            assert tag==handle
                            age=payload[7]
                            timer=(*f[:6],age,0,2,*f[9:])
                            assert age==decision[3] and payload[1]==age-f[6]
                            assert tuple(payload[3:7])==device.decide(timer)
                            irq=dict(result=payload,fields=timer,expected=reference(Law(**fixture["law"]),timer))
                        after=g.inspect()
                        assert after["timer_events"]-before["timer_events"]==int(bool(handle))
                        assert after["uart_overruns"]==0 and after["writable_executable_pages"]==0
                        observations.append(dict(fields=f,decision=accepted,expected=reference(Law(**fixture["law"]),f),
                                                 requested_timer=bool(handle),irq=irq))
            records.append(dict(phase=phase,prompt=fixture["prompt"],packets=packets,receipts=receipts,
                                observations=observations,passes=meta["forward_passes"],revision=device.program.revision))
    return records


def compact(pair):
    observations=[o for step in pair for o in step["observations"]]
    irq=[o["irq"] for o in observations if o["irq"]]
    return dict(observations=len(observations),requested_behavior=sum(tuple(o["decision"])==tuple(o["expected"]) for o in observations),
                model_timed_irqs=len(irq),irq_behavior=sum(tuple(e["result"][3:7])==tuple(e["expected"]) for e in irq),
                compiler_mismatches=0,model_calls=sum(s["passes"] for s in pair),
                delays_ms=sorted({e["result"][1] for e in irq}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--image",type=Path)
    p.add_argument("--all",action="store_true")
    p.add_argument("--wording",choices=["canonical","independent"],default="canonical")
    p.add_argument("--adapter",default="typed-42")
    p.add_argument("--out",type=Path)
    p.add_argument("--summary",type=Path)
    a=p.parse_args()
    labels=[f"{m}-{s}" for m in ("native","typed") for s in SEEDS] if a.all else [a.adapter]
    with tempfile.TemporaryDirectory() as tmp:
        image=a.image or build(tmp)
        rows={f"{m}-{w}":trial(image,a.models/m,w) for m in labels
              for w in (("canonical","independent") if a.all else [a.wording])}
    summary={k:compact(v) for k,v in rows.items()}
    for path,obj in ((a.out,rows),(a.summary,summary)):
        if path: write(path,obj)
    print(json.dumps(summary,indent=2,sort_keys=True))
