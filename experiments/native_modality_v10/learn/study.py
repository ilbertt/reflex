"""Fit frozen-model readouts, independently execute predictions and export numerical parameters."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file,load_file
from .corpus import cases,objects
from .features import read
from .model import ARMS,SEEDS,binary,decode,fit,tape
from .oracle import evaluate


def write(path,data):
    if path.suffix==".gz":
        path.write_bytes(gzip.compress(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    else:
        path.write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n")


def load(path):
    data=path.read_bytes()
    if path.suffix==".gz":data=gzip.decompress(data)
    return json.loads(data)


def report(rows):
    groups={r["group"] for r in rows}
    return dict(n=len(rows),exact=sum(r["exact"] for r in rows),valid=sum(r["valid"] for r in rows),
                abstained=sum(r["rows"]==[] for r in rows),groups=len(groups),
                groups_exact=sum(all(r["exact"] for r in rows if r["group"]==g) for g in groups),
                probes=sum(r["probes"] for r in rows))


def recorded(row,result):
    s=evaluate(result["rows"],row)
    return dict(id=row["id"],group=row["group"],prompt=row["prompt"],**(result|s),
                fold=row.get("fold",False),ambiguous=row.get("ambiguous",False))


def predict_panel(rows,features,idx,weights,classes):
    return [recorded(row,decode(features[row["prompt"]][idx],weights,classes,objects(row["prompt"]))) for row in rows]


class Readout:
    def __init__(self,root,arm):
        self.idx=0 if arm=="foundation" else 1
        self.seed=load(root/"selection.json")[arm]
        self.path=root/f"{arm}-{self.seed}"
        self.w=load_file(str(self.path/"head.safetensors"));self.classes=load(self.path/"codec.json")
    def __call__(self,prompt,q,c):
        return decode((q,c)[self.idx],self.w,self.classes,objects(prompt))


def study(root,support,held_features,held,stage):
    root.mkdir(exist_ok=True,parents=True)
    train,dev=cases("train"),cases("dev")
    features=read(support)
    corpus=dict(train=train,dev=dev)
    def save(name,data):
        if stage=="replay":
            assert load(root/name)==json.loads(json.dumps(data)),name
        else:write(root/name,data)
    def persist(folder,weights,classes):
        if stage=="fit":
            folder.mkdir(exist_ok=True)
            save_file({k:np.ascontiguousarray(v) for k,v in weights.items()},str(folder/"head.safetensors"))
            write(folder/"codec.json",classes)
        else:
            old=load_file(str(folder/"head.safetensors"));assert old.keys()==weights.keys()
            for k in old:np.testing.assert_array_equal(weights[k],old[k],err_msg=str(folder)+"/"+k)
            assert load(folder/"codec.json")==classes
    save("corpus.json.gz",corpus)
    scores={};selected={};special={}
    for arm in ARMS:
        idx=0 if arm=="foundation" else 1
        for seed in SEEDS:
            fit_rows=train
            teachers=[r["rows"] for r in train]
            if arm=="distilled":
                # Seed-matched foundation teacher, success certified by offline execution, not deployed.
                donors=special[seed]
                fit_rows=[r for r,d in zip(train,donors) if d["exact"]]
                teachers=[d["rows"] for d in donors if d["exact"]]
                if not fit_rows:raise ValueError("no verified foundation support")
            targets=[tape(program,objects(r["prompt"])) for r,program in zip(fit_rows,teachers,strict=True)]
            x=np.stack([features[r["prompt"]][idx] for r in fit_rows])
            w,classes=fit(x,targets,seed)
            label=f"{arm}-{seed}";p=root/label
            persist(p,w,classes)
            tr=predict_panel(train,features,idx,w,classes)
            dv=predict_panel(dev,features,idx,w,classes)
            if arm=="foundation":special[seed]=tr
            save(label+"/support.json.gz",tr);save(label+"/dev.json.gz",dv)
            scores[label]=dict(support=report(tr),dev=report(dv),fit_rows=len(fit_rows),constant_slots=sum(len(c)==1 for c in classes))
        selected[arm]=min(SEEDS,key=lambda s:(-scores[f"{arm}-{s}"]["dev"]["exact"],s))
        p=root/f"{arm}-{selected[arm]}"
        image=binary(load_file(str(p/"head.safetensors")),load(p/"codec.json"))
        if stage=="fit":(root/(arm+".bin")).write_bytes(image)
        else:assert image==(root/(arm+".bin")).read_bytes()
    save("selection.json",selected);save("fit-summary.json",scores)
    print("selection",selected, flush=True)
    for k,s in scores.items():print(k,"train",s["support"]["exact"],"dev",s["dev"]["exact"],"of",s["dev"]["n"],flush=True)
    if held:
        rows=load(held);features=read(held_features)
        stats={}
        for arm in ARMS:
            idx=0 if arm=="foundation" else 1
            for seed in SEEDS:
                label=f"{arm}-{seed}";p=root/label
                out=predict_panel(rows,features,idx,load_file(str(p/"head.safetensors")),load(p/"codec.json"))
                save(label+"/held.json.gz",out)
                stats[label]=report(out)
        save("held-summary.json",stats);print(stats,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("fit","replay"))
    p.add_argument("--out",type=Path,required=True);p.add_argument("--support",type=Path,required=True)
    p.add_argument("--held",type=Path);p.add_argument("--held-features",type=Path)
    a=p.parse_args();study(a.out,a.support,a.held_features,a.held,a.stage)
