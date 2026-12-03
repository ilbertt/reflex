"""Explore grammar-only decoding and the effect of the fitted last-block LoRA update."""
import argparse
from pathlib import Path
import numpy as np
import torch
from experiments.native_modality_v9.abi.objects import extract
from experiments.native_modality_v9.bench.panel import cases
from .corpus import INSPECT,lawset
from .dataset import batch_data,load_json,write_json
from .export import load
from .features import read_features
from .grammar import decode
from .study import evaluate,aggregate,check_write
from .behavior import compare


def legal_panel(head,labels,rows,cache,objects):
    def predict(items):
        b=batch_data(items,cache,objects,{l:i for i,l in enumerate(labels)})
        with torch.inference_mode():op,field,ptr,_=head(b)
        return [decode(o.numpy(),f.numpy(),p.numpy(),objects[r["prompt"]],r.get("active",31))
                for o,f,p,r in zip(op,field,ptr,items,strict=True)]
    rec=[];second=[]
    for row,actions in zip(rows,predict(rows),strict=True):
        objs=objects[row["prompt"]]
        v=compare(row,objs,actions)
        inspected=len(actions)==1 and actions[0][0]==INSPECT
        feedback=1 if inspected else -v["status"] if v["status"] not in (0,6) else 0
        second.append(dict(row,feedback=feedback))
        rec.append(dict(id=row["id"],group=row["group"],first=actions,one_shot=v,passes=1+int(bool(feedback)),
                        feedback=feedback,inspected=inspected))
    for row,z,new in zip(rows,rec,predict(second),strict=True):
        final=new if z["feedback"] else z["first"]
        z.update(second=final if z["feedback"] else None,interactive=compare(row,objects[row["prompt"]],final))
    return rec


def analyze(out,features,replay):
    rows=cases();dev=lawset("dev")
    cache=read_features(features,dev+rows)
    objects={text:extract(text) for text in cache}
    records={};summary={}
    picked=load_json(out/"selection.json")["selected"]
    for seed in (42,91,137):
        for mode in ("pointer","lora"):
            key=f"{mode}-{seed}"
            model,labels=load(out/key)
            a=legal_panel(model,labels,dev,cache,objects)
            b=legal_panel(model,labels,rows,cache,objects)
            summary[key]=dict(dev=aggregate(a),held=aggregate(b))
            records[key]=dict(dev=a,held=b)
            print(key,"legal dev",aggregate(a)["one_shot"]["exact"],"held",aggregate(b)["one_shot"]["exact"],
                  aggregate(b)["interactive"]["exact"],flush=True)
            if mode=="lora":
                with torch.no_grad():model.wb.zero_()
                ablate=evaluate(model,labels,rows,cache,objects)
                orig=load_json(out/key/"held.json.gz")
                summary[key]["zero_delta"]=dict(**aggregate(ablate),
                    unchanged_streams=sum(x["first"]==y["first"] for x,y in zip(orig,ablate,strict=True)))
                records[key]["zero_delta"]=ablate
    check_write(out/"followup.json.gz",records,replay)
    check_write(out/"followup-summary.json",summary,replay)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--features",type=Path,required=True)
    p.add_argument("--replay",action="store_true");a=p.parse_args()
    torch.set_num_threads(2)
    analyze(a.out,a.features,a.replay)
