"""Generate, modify and verify one persistent resource policy on a fresh synthetic volume."""
import argparse
import json
from pathlib import Path
import torch

from . import suite
from .model_codec import MEMORY
from .model_net import Policy
from .model_run import generate,guard,learned_bank

SCENARIOS=("thumbnail","priority","archive","cross")

def run(path,scenario,device):
    model,cfg=Policy.load(path,device)
    arm=cfg["arm"]
    bank,_=learned_bank(model,arm) if arm in MEMORY else ({},[])
    case=suite.cases("demo")[SCENARIOS.index(scenario)]
    def produce(request,world):
        with guard(arm):return generate(model,request,world,arm)
    return suite.live(case,produce,bank)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--adapter",type=Path,required=True);p.add_argument("--scenario",choices=SCENARIOS,required=True)
    p.add_argument("--device",default="cpu");p.add_argument("--out",type=Path)
    a=p.parse_args();torch.set_num_threads(1);d=run(a.adapter,a.scenario,a.device)
    for n,(request,phase) in enumerate(zip(d["requests"],d["phases"],strict=True),1):
        print(f"Request {n}: {request}");print(f"Verified transitions: {sum(x['correct'] for x in phase)}/{len(phase)}")
    print("Pending jobs at change:",d["pending_at_change"],"| Preserved state:",d["preserved_jobs"])
    print("Incorrect events under previous policy:",d["old_policy_incorrect_events"])
    print("Invalid edit rolled back:",d["rollback"],"| Complete functional success:",d["success"])
    if a.out:a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
