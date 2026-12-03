"""Reconstruct concise live paths and a representative failure from the complete neural records."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from . import corpus
from .storage import Storage

def snapshot(store):
    return {f["id"]:[f["path"],hashlib.sha256(f["content"]).hexdigest()] for f in store.snapshot() if f["kind"]=="file"}

def create(data):
    with gzip.open(data/"storage/interactive_memory-42/evaluation.json.gz","rt") as f:raw=json.load(f)
    demo=raw["demo"]
    a,b=corpus.demo_pair()
    device=corpus.build(a,memory=True,learned_library=raw["library"])
    tree=snapshot(device)
    file=min(tree)
    example=dict(initial=tree[file],file_handle=file)
    arrivals=corpus.layout(a)[1]
    steps=[]
    for phase,case,events in (("first",a,arrivals[:2]),("second",b,arrivals[2:4])):
        g=demo[phase]["generation"]
        assert [list(device.step(p)) for p in g["packets"]]==g["receipts"]
        example[phase]=snapshot(device)[file]
        sample=[]
        for event in events:
            assert device.arrive(event)[0]==0
            sample.append(snapshot(device)[max(snapshot(device))][0])
        steps.append(dict(request=case.prompt,packets=g["packets"],statuses=[r[0] for r in g["receipts"]],
                          observed_file_after_arrivals=sample,execution=demo[phase]["execution"]["success"]))
        device=Storage.load(device.dump())
    assert example["initial"][1]==example["first"][1]==example["second"][1]
    failures=[r for r in raw["trials"]["test/primary"] if r["cohort"]=="composition" and not r["execution"]["success"]]
    failed=min(failures,key=lambda r:r["case"])
    return dict(preselected_controller="interactive_memory-42",live_policy=steps,example=example,
                rollback=demo["invalid_candidate"],independent_workers=demo["independent_event_processes"],
                failure=dict(case=failed["case"],prompt=failed["prompt"],packets=failed["generation"]["packets"],
                             statuses=[r[0] for r in failed["generation"]["receipts"]],
                             differing_paths=failed["execution"]["initial_state"]["differing_paths"],
                             contents_preserved=failed["execution"]["preservation"]))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.write_text(json.dumps(create(a.data),indent=2,sort_keys=True)+"\n")
