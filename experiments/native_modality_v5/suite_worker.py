"""Model-free event worker. The bearer volume ticket travels only over the subprocess pipe."""
import json
from pathlib import Path
import sys

from .suite_cases import cases, scenario,revised
from .suite_oracle import Truth, phase
from .device import World
from experiments.native_modality_v4.controller_demo import kernel_at


def live_inputs(c):
    init,tape=scenario(c)
    cut={"image":6,"priority":3,"archive":4}[c.spec.family]
    extra=dict(id=500,file=10,work=0,ready=0,priority=1,cost=9,memory=1,due=100)
    pinned=(c.spec.source,tape[cut-1][0][1],10,0,85,2,0)
    return Truth(init),tape[:cut],tape[cut:],extra,pinned


def post_change_oracle(c):
    truth,first,remaining,extra,pinned=live_inputs(c)
    for ev,change in first:truth.change(change);truth.tick(c.spec,ev)
    truth.change(("job",extra))
    if c.spec.family=="image":truth.tick(c.spec,pinned)
    return truth,remaining


def run(case_id, which, db, ticket):
    c=next(c for c in cases("demo") if c.key==case_id)
    truth,first,remaining,extra,pinned=live_inputs(c)
    world=World.reopen(kernel_at(Path(db)),ticket)
    if which=="before":
        rows=phase(world,truth,c.spec,first)
        try:world.add_job(extra);extra_added=True
        except ValueError:extra_added=False
        truth.change(("job",extra))
        if c.spec.family=="image":rows+=phase(world,truth,c.spec,[(pinned,None)])
    elif which=="after":
        truth,remaining=post_change_oracle(c)
        rows=phase(world,truth,revised(c).spec,remaining)
        extra_added=None
    else:raise ValueError(which)
    loaded=sorted(set(sys.modules)&{"torch","transformers","safetensors"})
    if loaded:raise RuntimeError("neural library loaded in event-only worker")
    return dict(rows=rows,neural_modules=loaded,extra_job_added=extra_added)


if __name__=="__main__":
    if len(sys.argv)!=4:raise SystemExit("usage: suite_worker DEMO_KEY before|after DATABASE")
    print(json.dumps(run(*sys.argv[1:],sys.stdin.buffer.read(25)),separators=(",",":")))
