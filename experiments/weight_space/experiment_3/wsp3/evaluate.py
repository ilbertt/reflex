"""Separate original-retention and new-capability closed-loop evaluation."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from wsp2.data import load_scenarios as load2_scenarios
from wsp2.machine import RawSandbox
from wsp2.observations import observe as observe2
from wsp2.fields import reference_fields as reference2

from .extended import (FIELD_OPS, ExtendedSandbox, F, MAX_STEPS, encode9,
                       load_scenarios, load_split, observe, reference)
from .policy import load_policy
from .train import accuracy, seqs2, seqs3


def decode9(out):
    op=int(out[0][0].argmax(-1));regs=[int(out[j][0].argmax(-1)) for j in range(1,4)]
    b=(out[4][0]>0).cpu().int().tolist();imm=sum(v<<i for i,v in enumerate(b));imm=imm-4096 if imm&2048 else imm
    return F(FIELD_OPS[op],*regs,imm)


@torch.no_grad()
def rollout_new(model,s,device,capture=False):
    env=ExtendedSandbox(s);h=model.initial(1,device);expected=reference(s);rows=[];taken=faults=correct=0;error=""
    for step in range(MAX_STEPS):
        if env.halted:break
        obs=observe(env);x=torch.from_numpy(obs[None]).to(device)
        try:h,out=model.step(x,h);pred=decode9(out);word=encode9(pred);env.execute(word);taken+=1
        except Exception as exc:faults+=1;error=f"{type(exc).__name__}: {exc}";break
        ok=step<len(expected) and pred==expected[step];correct+=ok
        if capture:rows.append({"step":step,"pc":env.cpu.pc,"observation":obs.tolist(),"expected":expected[step].__dict__ if step<len(expected) else None,
            "predicted":pred.__dict__,"word":word,"correct":ok,"logits":[o[0].cpu().numpy().tolist() for o in out],
            "gru_hidden":h[1][0].cpu().numpy().tolist(),"base_hidden":h[0][0].cpu().numpy().tolist(),"events":list(env.events)})
    reachable=any(f.op in ("lw","sw","beq","blt","jal") for f in expected)
    return {"scenario_id":s.scenario_id,"ops":list(s.ops),"outcomes":list(s.outcomes),"success":env.verify_final(),
            "new_reachable":reachable,"completed":env.halted,"steps":len(rows) if capture else taken,"correct_steps":correct,"faults":faults,
            "events":env.events,"error":error,**({"records":rows} if capture else {})}


@torch.no_grad()
def rollout_old(model,s,device,capture=False):
    env=RawSandbox(s);h=model.initial(1,device);expected=reference2(s);taken=correct=0;rows=[]
    for step in range(48):
        if env.halted:break
        raw=observe2(env);obs=np.zeros(70,np.float32);obs[:60]=raw;x=torch.from_numpy(obs[None]).to(device)
        try:h,out=model.step(x,h);pred=decode9(out);word=encode9(pred);env.execute(word);taken+=1
        except Exception:break
        correct+=int(step<len(expected) and pred==expected[step])
        if capture:rows.append({"step":step,"expected":expected[step].__dict__ if step<len(expected) else None,"predicted":pred.__dict__,"events":list(env.events)})
    return {"scenario_id":s.scenario_id,"ops":list(s.ops),"outcomes":list(s.outcomes),"success":env.verify_final(),
            "completed":env.halted,"steps":taken,"correct_steps":correct,"faults":0,"events":env.events,
            **({"records":rows} if capture else {})}


def summary(rows):
    def avg(k,fn=None):
        r=rows if fn is None else [x for x in rows if fn(x)];return float(np.mean([x[k] for x in r])) if r else None
    good=[r for r in rows if r["success"]]
    return {"scenarios":len(rows),"task_success":avg("success"),"completion":avg("completed"),
            "mean_steps":avg("steps"),"mean_steps_success":float(np.mean([r["steps"] for r in good])) if good else None,
            "instruction_accuracy":sum(r["correct_steps"] for r in rows)/max(1,sum(r["steps"] for r in rows)),
            "recovery_success":avg("success",lambda r:len(r["outcomes"])>1 and r["outcomes"][-1]=="success"),
            "acquisition_success":avg("success",lambda r:r.get("new_reachable",False)),
            "acquisition_scenarios":sum(r.get("new_reachable",False) for r in rows),
            "copy_success":avg("success",lambda r:r.get("new_reachable",False) and "copy" in r["ops"]),
            "branch_write_success":avg("success",lambda r:r.get("new_reachable",False) and "bwrite" in r["ops"]),
            "long_horizon_success":avg("success",lambda r:r.get("new_reachable",False) and len(r["ops"])>=3),
            "execution_fault_rate":sum(r["faults"] for r in rows)/max(1,sum(r["steps"] for r in rows))}


@torch.no_grad()
def latency(model,device):
    x=torch.zeros(1,70,device=device);h=model.initial(1,device)
    for _ in range(10):h,_=model.step(x,h)
    if device=="mps":torch.mps.synchronize()
    t=time.perf_counter()
    for _ in range(100):h,_=model.step(x,h)
    if device=="mps":torch.mps.synchronize()
    return {"step_us":(time.perf_counter()-t)/100*1e6}


def evaluate(model,exp2,data,device):
    out={"mode":model.mode,"parameters":sum(p.numel() for p in model.parameters()),
         "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),"retention":{},"new":{}}
    for split in ("test","ood"):
        rows=[rollout_old(model,s,device) for s in load2_scenarios(Path(exp2)/"results/data",split)[:64]]
        out["retention"][split]={"closed_loop":summary(rows),"teacher_forced_word_accuracy":accuracy(model,seqs2(exp2,split),device)}
    for split in ("val","test","ood"):
        rows=[rollout_new(model,s,device) for s in load_scenarios(data,split)[:64]]
        out["new"][split]={"closed_loop":summary(rows),"teacher_forced_word_accuracy":accuracy(model,seqs3(data,split),device)}
    out["inference"]=latency(model,device);return out


def main():
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",required=True);p.add_argument("--exp2",default="experiments/weight_space/experiment_2")
    p.add_argument("--data",default="experiments/weight_space/experiment_3/results/data");p.add_argument("--out",required=True)
    p.add_argument("--device",default="mps" if torch.backends.mps.is_available() else "cpu");a=p.parse_args();m,c=load_policy(a.checkpoint,a.device)
    r=evaluate(m,a.exp2,a.data,a.device);r["metadata"]=c["metadata"];Path(a.out).write_text(json.dumps(r,indent=2)+"\n")
    print(a.checkpoint,"retention OOD",r["retention"]["ood"]["closed_loop"]["task_success"],"new OOD",r["new"]["ood"]["closed_loop"]["task_success"])


if __name__=="__main__":main()
