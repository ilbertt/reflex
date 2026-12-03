"""Fresh neural packets sent directly to a freestanding guest over binary UART."""
import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import torch

from experiments.native_modality_v6 import scheduler, suite
from experiments.native_modality_v6.schedule_abi import PolicyDevice, A, E
from experiments.native_modality_v6.pool_crossover import endpoints
from .guest import Guest, build


def blocked(*args, **kwargs):
    raise AssertionError("a text/program codec or offline reference entered the live path")


def sample_fields():
    for event in E:
        for cls in (1, 2, 3):
            for cpu in (0, 12, 13):
                yield (cls, 2, 3, 1, 8, cpu, 40, int(cpu == 13), int(event))


def run_pair(image, adapter, canonical):
    emit = scheduler.load_emitter(adapter)
    if adapter.name.startswith("assembly"):
        raise ValueError("This path requires a native numerical emitter")
    rows = []
    with Guest(image) as guest:
        desc = guest.step([int(A.DISCOVER)])
        assert desc[:2] == (0,7) and len(desc) == 24
        cat = tuple(tuple(desc[i:i+3]) for i in range(2,23,3))
        device = PolicyDevice(cat)
        for case in endpoints(canonical):
            rev = device.program.revision
            with ExitStack() as guard:
                for target in (scheduler.Lexical,):
                    for codec in ("parse","encode"):
                        guard.enter_context(patch.object(target,codec,blocked))
                guard.enter_context(patch.object(suite,"teacher",blocked))
                guard.enter_context(patch.object(json,"dumps",blocked))
                guard.enter_context(patch.object(json,"loads",blocked))
                guard.enter_context(patch("subprocess.Popen",blocked))
                packets, meta = emit(case.prompt,cat,rev)
                assert all(isinstance(p,list) and all(type(x) is int for x in p) for p in packets)
                replies = [guest.step(p) for p in packets]
                before = guest.inspect()
                probes = [(f,guest.decide(f)) for f in sample_fields()]
                # The adapter subscribes to hardware timer events. A host-supplied
                # deadline tests delivery independently of learned deadline selection.
                fields = (1,2,3,1,8,13,40,0,int(E.ARRIVAL))
                arm = guest.arm(15,fields)
                seq, event = guest.wait_event()
                after = guest.inspect()
            assert replies == [device.step(p) for p in packets]
            for f,observed in probes:
                assert observed == device.decide(f)
            timer_fields = (*fields[:-1],int(E.TIMER))
            assert seq==arm and tuple(event[3:6])==device.decide(timer_fields)
            assert event[2]==device.program.revision and event[1]==15 and after["timer_events"]==before["timer_events"]+1
            assert after["uart_overruns"]==0 and after["writable_executable_pages"]==0
            verdict=suite.check(replace(case,revision=rev),packets,cat)
            rows.append(dict(prompt=case.prompt,previous_revision=rev,packets=packets,replies=replies,
                             forward_passes=meta["forward_passes"],semantic_pass=verdict["success"],
                             revision=device.program.revision,events=device.program.events,
                             probes=probes,timer=event,arm=arm,guest=after,
                             timer_bound=int(E.TIMER) in device.program.events))
            if device.program.revision==rev:
                assert guest.step([int(A.ABORT)])==device.step([A.ABORT])
    return rows


def compact(rows):
    return {key:dict(requests=len(pair),semantic_passes=sum(r["semantic_pass"] for r in pair),
                     successful_pair=all(r["semantic_pass"] for r in pair),
                     guest_probe_matches=sum(len(r["probes"]) for r in pair),
                     timer_irqs=len(pair),subscribed_timer_irqs=sum(r["timer_bound"] for r in pair),
                     neural_generations=sum(r["forward_passes"] for r in pair))
            for key,pair in rows.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models",type=Path,required=True)
    parser.add_argument("--image",type=Path)
    parser.add_argument("--all",action="store_true",help="run every full-support native model")
    parser.add_argument("--adapter",default="typed-42")
    parser.add_argument("--canonical",action="store_true")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--summary",type=Path)
    a=parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        image=a.image or build(tmp)
        labels=([f"{m}-{s}" for m in ("joint","separate","typed") for s in (42,91,137)] if a.all else [a.adapter])
        rows={f"{label}-{'canonical' if canon else 'independent'}":run_pair(image,a.models/label,canon)
              for label in labels for canon in ((False,True) if a.all else [a.canonical])}
    stats=compact(rows)
    for target,data in ((a.out,rows),(a.summary,stats)):
        if target:
            target.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n")
    print(json.dumps(stats,indent=2,sort_keys=True))


if __name__=="__main__":
    main()
