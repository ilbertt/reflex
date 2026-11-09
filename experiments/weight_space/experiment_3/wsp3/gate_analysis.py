"""Measure learned gate activation on original and held-out new trajectories."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from wsp2.data import load_scenarios as load2
from wsp2.machine import RawSandbox
from wsp2.observations import observe as observe2

from .extended import ExtendedSandbox, MAX_STEPS, load_scenarios, observe
from .policy import load_policy


@torch.no_grad()
def gate_values(model,s,device,new):
    env=ExtendedSandbox(s) if new else RawSandbox(s);h=model.initial(1,device);values=[]
    for _ in range(MAX_STEPS if new else 48):
        if env.halted:break
        raw=observe(env) if new else observe2(env)
        if not new:
            x=np.zeros(70,np.float32);x[:60]=raw;raw=x
        h,_=model.step(torch.from_numpy(raw[None]).to(device),h)
        values.append(float(torch.sigmoid(model.gate(h[1])).item()))
        # Follow the deterministic reference to measure gate generalization on
        # valid original and new states, independently of action correctness.
        from .extended import encode9,reference
        from wsp2.fields import encode as encode2,reference_fields
        f=(reference(s) if new else reference_fields(s))[min(len(values)-1,len(reference(s) if new else reference_fields(s))-1)]
        env.execute(encode9(f) if new else encode2(f))
    return values


def main():
    p=argparse.ArgumentParser();p.add_argument("--root",default="experiments/weight_space/experiment_3")
    p.add_argument("--exp2",default="experiments/weight_space/experiment_2");p.add_argument("--device",default="mps");a=p.parse_args();out={}
    for seed in (0,1,2):
        path=Path(a.root)/f"checkpoints/gated_combined_n512_seed{seed}.pt";m,_=load_policy(path,a.device)
        old=[v for s in load2(Path(a.exp2)/"results/data","test")[:16] for v in gate_values(m,s,a.device,False)]
        new=[v for s in load_scenarios(Path(a.root)/"results/data","ood")[:16] for v in gate_values(m,s,a.device,True)]
        out[str(seed)]={"original_gate_mean":float(np.mean(old)),"new_ood_gate_mean":float(np.mean(new)),
                        "original_gate_std":float(np.std(old)),"new_ood_gate_std":float(np.std(new))}
    Path(a.root,"results/gate_analysis.json").write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out,indent=2))


if __name__=="__main__":main()
