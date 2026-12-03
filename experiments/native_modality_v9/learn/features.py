"""Cache selected real pretrained activations for a prescribed crop of the final FFN."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from .corpus import lawset
from .model import collapse


def key(text):
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def read_features(directory,rows):
    cache={}
    for text in dict.fromkeys(r["prompt"] for r in rows):
        with np.load(directory/(key(text)+".npz"),allow_pickle=False) as rec:
            cache[text]={k:rec[k] for k in rec}
    return cache


def generate(source,directory,rows,quant,device):
    from experiments.native_modality_v9.infer.host import Features
    import torch
    torch.set_num_threads(2)
    directory.mkdir(exist_ok=True,parents=True)
    model=Features(source,quant=quant,device=device)
    np.savez(directory/"metadata.npz",dim=model.dim,ffn_width=model.ffn_width,gain=model.gain,eps=model.eps)
    texts=list(dict.fromkeys(r["prompt"] for r in rows))
    for i,text in enumerate(texts):
        dest=directory/(key(text)+".npz")
        if not dest.exists():
            vals=collapse(model.features(text),model.gain,model.eps)
            np.savez_compressed(dest,**vals)
        if i%50==0:print("features",i,"/",len(texts),flush=True)
    print("completed",len(texts),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--held",action="store_true")
    p.add_argument("--float",action="store_true")
    p.add_argument("--device",default="mps")
    a=p.parse_args()
    if a.held:
        from experiments.native_modality_v9.bench.panel import cases
        rows=cases()
    else:rows=lawset("train")+lawset("dev")
    generate(a.source,a.out,rows,not a.float,a.device)
