"""Train or evaluate registered Reflex v5 experimental controller arms."""
import argparse
import gzip
import json
from pathlib import Path
import random
import time
import numpy as np
import torch

from .model_codec import ARMS
from .model_data import sequences, Batches
from .model_net import Policy
from .model_run import evaluate, sync


def save(path,data):
    if path.suffix==".gz":
        with path.open("wb") as file, gzip.GzipFile(filename="",fileobj=file,mode="wb",mtime=0) as f:
            f.write(json.dumps(data,separators=(",",":"),allow_nan=False).encode())
    else:path.write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n")


def fit(root,arm,seed,device,steps,batch,coverage,hidden):
    rng=np.random.default_rng(seed);random.seed(seed);torch.manual_seed(seed)
    traces,banks,nodes=sequences(arm,coverage)
    native=Batches(traces,banks,nodes,False,device) if arm!="assembly" else None
    lexical=Batches(traces,banks,nodes,True,device) if arm in ("assembly","progressive") else None
    model=Policy(hidden).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
    if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
    sync(device);start=time.perf_counter();positions=0;history=[]
    for step in range(1,steps+1):
        txt=arm=="assembly" or (arm=="progressive" and step<=steps//4)
        src=lexical if txt else native
        idx=rng.integers(0,len(traces),size=batch)
        loss=model.loss(src.get(idx,arm,txt),arm,txt)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        positions+=int(src.lengths[idx].sum())
        if step==1 or step%200==0 or step==steps:
            history.append([step,round(float(loss.detach()),6),positions])
            print(arm,seed,history[-1],flush=True)
    sync(device);elapsed=time.perf_counter()-start
    config=dict(arm=arm,seed=seed,hidden=hidden,steps=steps,batch=batch,coverage=coverage)
    root.mkdir(exist_ok=True,parents=True)
    model.save(root/"adapter.safetensors",config)
    save(root/"training.json",dict(**config,seconds=elapsed,targets=positions,targets_per_second=positions/elapsed,
         peak_allocated_bytes=torch.cuda.max_memory_allocated() if device.type=="cuda" else None,
         parameters=sum(p.numel() for p in model.parameters()),examples=len(traces),history=history,
         gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,torch=str(torch.__version__)))


def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("fit","evaluate","both"));p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cuda");p.add_argument("--arm",choices=ARMS,default="typed")
    p.add_argument("--seed",type=int,default=42);p.add_argument("--coverage",choices=("full","limited"),default="full")
    p.add_argument("--steps",type=int,default=800);p.add_argument("--batch",type=int,default=20);p.add_argument("--hidden",type=int,default=96)
    a=p.parse_args();torch.set_num_threads(1);device=torch.device(a.device)
    if a.stage in ("fit","both"):fit(a.out,a.arm,a.seed,device,a.steps,a.batch,a.coverage,a.hidden)
    if a.stage in ("evaluate","both"):
        model,cfg=Policy.load(a.out/"adapter.safetensors",device)
        raw,summary=evaluate(model,cfg["arm"],cfg["seed"],cfg["coverage"])
        save(a.out/"records.json.gz",raw);save(a.out/"summary.json",summary)

if __name__=="__main__":main()
