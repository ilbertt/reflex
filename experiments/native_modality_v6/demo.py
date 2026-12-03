"""Fresh unprivileged two-worker demonstration with numerical policy replacement and verified bytes."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import torch
from . import suite
from .legacy_image import image_factory
from .pool_benchmark import encode,execute
from .pool_crossover import execute_pair,audit_one
from .scheduler import load_emitter

def demo(path,v5,scenario,canonical):
    emit=load_emitter(path,"cpu");image,source=image_factory(v5)
    if scenario=="held":
        raw=execute_pair(emit,image,canonical)
        verdict=audit_one(raw,image)
    else:
        a,b=suite.cases("live")[:2]
        if canonical:
            a=replace(a,prompt=suite.wording(a.law,0));b=replace(b,prompt="Change the installed rule. "+suite.wording(b.law,0))
        packets,g,_=encode(emit,a,suite.catalog(a),0)
        raw=execute(a,543,None,packets,emit=emit,new_case=b,image_factory=image);raw["initial_generation"]=g
        edit=raw["edit"]
        verdict=dict(correct_outputs=raw["counts"]["correct_outputs"],jobs=raw["counts"]["total"],initial_policy=raw["semantics"]["success"],
                     revised_policy=edit and edit["semantic"]["success"],pending_at_change=edit and edit["pending_at_change"],
                     preserved=edit and edit["preserved"],invalid_edit_rejected=raw["invalid_unchanged"])
    return dict(adapter=Path(path).name,scenario=scenario,canonical=canonical,workload=source,verdict=verdict,record=raw)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--adapter",type=Path,required=True);p.add_argument("--v5",type=Path,required=True)
    p.add_argument("--scenario",choices=("change","held"),default="change");p.add_argument("--canonical",action="store_true");p.add_argument("--out",type=Path)
    a=p.parse_args();torch.set_num_threads(1);r=demo(a.adapter,a.v5,a.scenario,a.canonical)
    print(json.dumps(r["verdict"],indent=2))
    if a.out:
        with a.out.open("x") as f:json.dump(r,f,indent=2,sort_keys=True)
