"""Instrumented reproduction of Experiment 2 hybrid interference."""
from __future__ import annotations

import argparse
import copy
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from wsp2.data import load_scenarios, load_split
from wsp2.evaluate import evaluate, rollout
from wsp2.model import construct_programmed, load, save
from wsp2.train import batch_tensors, loss_for, sequences, word_accuracy


def group(name):
    if name.startswith("event"): return "event"
    if name.startswith("transition"): return "transition"
    if name.startswith("op"): return "op"
    if name.startswith("regs"): return "register_heads"
    return "immediate_head"


def divergence(base, model, data, device):
    d = load_split(data, "val"); ids = sequences(d)[:16]
    x, y, mask = batch_tensors(d, ids, device)
    with torch.no_grad():
        ha0=base.initial_state(x.shape[0],device);hb0=model.initial_state(x.shape[0],device)
        hs_a=[];hs_b=[];first=[]
        for t in range(x.shape[1]):
            ha0,oa=base.step(x[:,t],ha0);hb0,ob=model.step(x[:,t],hb0)
            hs_a.append(ha0);hs_b.append(hb0)
            mismatch=(oa[0].argmax(-1)!=ob[0].argmax(-1))&mask[:,t]
            first.append(float(mismatch.float().mean()))
        ha=torch.stack(hs_a,dim=1);hb=torch.stack(hs_b,dim=1)
        hidden_l2=(ha-hb).norm(dim=-1)
    return {"hidden_l2_mean": float((hidden_l2 * mask).sum() / mask.sum()),
            "hidden_l2_final": float((ha[:, -1] - hb[:, -1]).norm(dim=-1).mean()),
            "opcode_mismatch_by_step": first}


def probe(base, model, data, device):
    d = load_split(data, "val"); ids = sequences(d)
    rows = [rollout(model, s, device, capture=True) for s in load_scenarios(data, "val")[:32]]
    first = []
    for r in rows:
        wrong = [z["step"] for z in r["records"] if not z["correct"]]
        first.append(wrong[0] if wrong else None)
    _, h = model(batch_tensors(d, ids[:16], device)[0])
    return {"val_word_accuracy": word_accuracy(model, d, ids, device),
            "probe_task_success": float(np.mean([r["success"] for r in rows])),
            "first_action_divergence": first,
            "hidden_zero_fraction": float((h == 0).float().mean()),
            "hidden_one_fraction": float((h == 1).float().mean()),
            "hidden_abs_mean": float(h.abs().mean()), **divergence(base, model, data, device)}


def train_variant(kind, base, data, device, epochs=10):
    model = copy.deepcopy(base); original = copy.deepcopy(base)
    if kind == "output_only":
        for n,p in model.named_parameters():
            if n.startswith(("event", "transition")): p.requires_grad_(False)
    lr = 1e-4 if kind == "small_lr_distance" else 3e-3
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    d = load_split(data, "train"); ids = sequences(d); history=[]
    for epoch in range(epochs+1):
        if epoch > 0:
            model.train()
            for start in range(0,len(ids),32):
                x,y,mask=batch_tensors(d,ids[start:start+32],device)
                out,_=model(x); loss=loss_for(out,y,mask)
                if kind == "small_lr_distance":
                    loss = loss + 0.1 * sum(((p-p0)**2).sum() for p,p0 in zip(model.parameters(),original.parameters()))
                if kind == "distillation":
                    with torch.no_grad(): teacher,_=base(x)
                    distill = 0
                    for j in range(4):
                        distill = distill + F.kl_div(F.log_softmax(out[j],-1),F.softmax(teacher[j],-1),reduction="none").sum(-1)
                    distill = distill + ((out[4]-teacher[4])**2).mean(-1)
                    loss = loss + (distill*mask).sum()/mask.sum()/5
                opt.zero_grad(set_to_none=True);loss.backward()
                grad={}
                for n,p in model.named_parameters():
                    if p.grad is not None:
                        g=group(n);grad[g]=grad.get(g,0)+float(p.grad.norm())**2
                opt.step()
        model.eval(); row={"epoch":epoch,**probe(base,model,data,device)}
        row["weight_delta_l2"]={}
        for n,p in model.named_parameters():
            g=group(n);delta=float((p-original.state_dict()[n]).norm())**2
            row["weight_delta_l2"][g]=row["weight_delta_l2"].get(g,0)+delta
        row["weight_delta_l2"]={k:v**.5 for k,v in row["weight_delta_l2"].items()}
        row["gradient_l2_last_batch"]={k:v**.5 for k,v in grad.items()} if epoch else {}
        history.append(row);print(kind,epoch,row["val_word_accuracy"],row["probe_task_success"],flush=True)
    return model,history


def main():
    p=argparse.ArgumentParser();p.add_argument("--root",default="experiments/weight_space/experiment_3")
    p.add_argument("--exp2",default="experiments/weight_space/experiment_2");p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--device",default="mps" if torch.backends.mps.is_available() else "cpu");a=p.parse_args()
    root=Path(a.root);data=Path(a.exp2)/"results/data";base=construct_programmed().to(a.device).eval()
    out={"variants":{},"measurement":"10 fixed epochs; 32-scenario closed-loop probe; full final test/OOD"};t0=time.perf_counter()
    for kind in ("full","output_only","small_lr_distance","distillation"):
        model,history=train_variant(kind,base,data,a.device,a.epochs)
        save(model,root/f"checkpoints/diagnostic_{kind}.pt",variant=kind,epochs=a.epochs)
        final=evaluate(model,data,a.device,splits=("test","ood"))
        out["variants"][kind]={"history":history,"final":final}
    out["runtime_seconds"]=time.perf_counter()-t0;out["peak_rss_mb"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
    (root/"results/diagnostics.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":main()
