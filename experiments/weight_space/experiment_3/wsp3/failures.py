"""Capture fixed-order extended OOD failures with both hidden trajectories."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluate import rollout_new
from .extended import load_scenarios
from .policy import load_policy


def main():
    p=argparse.ArgumentParser();p.add_argument("--root",default="experiments/weight_space/experiment_3")
    p.add_argument("--checkpoint",default="experiments/weight_space/experiment_3/checkpoints/residual_combined_n512_seed0.pt")
    p.add_argument("--device",default="mps");a=p.parse_args();root=Path(a.root);m,_=load_policy(a.checkpoint,a.device)
    out={"checkpoint":a.checkpoint,"selection":"first 12 fixed-order new OOD failures","failures":[]}
    for s in load_scenarios(root/"results/data","ood"):
        r=rollout_new(m,s,a.device,capture=True)
        if not r["success"]:out["failures"].append(r)
        if len(out["failures"])>=12:break
    (root/"results/failure_traces.json").write_text(json.dumps(out,indent=2)+"\n");print("captured",len(out["failures"]))


if __name__=="__main__":main()
