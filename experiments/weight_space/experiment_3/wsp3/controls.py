"""Frozen-base, random-GRU, and deterministic reference controls."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from wsp2.data import load_scenarios as load2
from wsp2.machine import RawSandbox
from wsp2.fields import encode as encode2,reference_fields as reference2

from .evaluate import rollout_new, rollout_old, summary
from .extended import ExtendedSandbox, encode9, load_scenarios, reference
from .policy import Policy3, save_policy
from .evaluate import evaluate


def deterministic(exp2,data):
    out={"parameters":0,"retention":{},"new":{}}
    for split in ("test","ood"):
        rows=[];t=time.perf_counter()
        for s in load2(Path(exp2)/"results/data",split):
            env=RawSandbox(s);fs=reference2(s)
            for f in fs:
                env.execute(encode2(f))
                if env.halted:break
            rows.append({"success":env.verify_final(),"completed":env.halted,"steps":len(fs),"correct_steps":len(fs),
                         "faults":0,"ops":list(s.ops),"outcomes":list(s.outcomes),"events":env.events})
        z=summary(rows);z["us_per_scenario"]=(time.perf_counter()-t)/len(rows)*1e6;out["retention"][split]={"closed_loop":z}
    for split in ("val","test","ood"):
        rows=[];t=time.perf_counter()
        for s in load_scenarios(data,split):
            env=ExtendedSandbox(s);fs=reference(s)
            for f in fs:
                env.execute(encode9(f))
                if env.halted:break
            rows.append({"success":env.verify_final(),"completed":env.halted,"steps":len(fs),"correct_steps":len(fs),
                         "faults":0,"ops":list(s.ops),"outcomes":list(s.outcomes),"events":env.events,
                         "new_reachable":any(f.op in ("lw","sw","beq","blt","jal") for f in fs)})
        z=summary(rows);z["us_per_scenario"]=(time.perf_counter()-t)/len(rows)*1e6;out["new"][split]={'closed_loop':z}
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument("--root",default="experiments/weight_space/experiment_3")
    p.add_argument("--exp2",default="experiments/weight_space/experiment_2");p.add_argument("--device",default="mps");a=p.parse_args()
    root=Path(a.root);data=root/"results/data"
    for mode in ("original","gru"):
        torch.manual_seed(0);m=Policy3(mode).to(a.device).eval();path=root/("checkpoints/original.pt" if mode=="original" else "checkpoints/gru_untrained.pt")
        save_policy(m,path,mode=mode,seed=0);r=evaluate(m,a.exp2,data,a.device)
        (root/("results/original.json" if mode=="original" else "results/gru_untrained.json")).write_text(json.dumps(r,indent=2)+"\n")
        print(mode,r["retention"]["ood"]["closed_loop"]["task_success"],r["new"]["ood"]["closed_loop"]["task_success"],flush=True)
    det=deterministic(a.exp2,data);(root/"results/deterministic.json").write_text(json.dumps(det,indent=2)+"\n")
    print("deterministic",det["retention"]["ood"]["closed_loop"]["task_success"],det["new"]["ood"]["closed_loop"]["task_success"])


if __name__=="__main__":main()
