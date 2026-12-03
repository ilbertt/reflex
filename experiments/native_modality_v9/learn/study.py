"""Fixed nine-fit study, dev-only selection, quantization and state-feedback comparisons."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import tempfile
import time

import numpy as np
from safetensors.torch import save_file
import torch

from experiments.native_modality_v9.abi.objects import extract
from .behavior import compare
from .corpus import lawset,INSPECT,REJECT
from .dataset import batch_data,emit,load_json,target_type,training_states,write_json
from .export import export,load
from .features import read_features
from .model import Head,train_loss

SEEDS=(42,91,137)
MODES=("closed","pointer","lora")


def chunked(model,b,labels,obj_list):
    out=[]
    for i in range(0,len(obj_list),32):
        out.extend(emit(model,{k:t[i:i+32] for k,t in b.items()},labels,obj_list[i:i+32]))
    return out


def evaluate(model,labels,rows,cache,objects):
    labelmap={label:i for i,label in enumerate(labels)}
    before=batch_data(rows,cache,objects,labelmap)
    from .corpus import STOP
    obj_list=[objects[r["prompt"]] for r in rows]
    predictions=chunked(model,before,labels,obj_list)
    feedback=[];records=[]
    for case,objs,actions in zip(rows,obj_list,predictions,strict=True):
        first=compare(case,objs,actions)
        requested=len(actions)==1 and actions[0][0]==INSPECT
        seen=1 if requested else -first["status"] if first["status"] not in (0,6) else 0
        feedback.append(dict(case,feedback=seen))
        records.append(dict(id=case["id"],group=case.get("group",case["id"]),prompt=case["prompt"],
             prior=case["prior"],active=case.get("active",31),target=case["target"],objects=objs,
             one_shot=first,first=actions,feedback=seen,inspected=requested))
    after=batch_data(feedback,cache,objects,labelmap)
    second=chunked(model,after,labels,obj_list)
    blind=chunked(model,before,labels,obj_list)
    for case,rec,new,unseen in zip(rows,records,second,blind,strict=True):
        # A plain information query is complete if its second response is still nonmutating.
        # Every first INSPECT is followed uniformly; target labels never decide whether to call again.
        follow=new if rec["feedback"] else rec["first"]
        demo=compare(case,rec["objects"],follow)
        rec.update(interactive=demo,second=follow if rec["feedback"] else None,
                   blind=unseen if rec["feedback"] else None,passes=1+int(bool(rec["feedback"])))
        assert unseen==rec["first"],"deterministic equal-budget control differs"
    return records


def aggregate(rows):
    out={"n":len(rows)}
    for stage in ("one_shot","interactive"):
        vals=[r[stage] for r in rows]
        fields=("exact","disposition","abi_valid","covered","operand_case","field_correct")
        out[stage]={k:sum(r[k] for r in vals) for k in fields}
        out[stage]["selected_operand_cases"]=sum(r["operand_case"] and r["operands_selected"] for r in vals)
        out[stage]["total_probes"]=sum(r["probes"] for r in vals)
        groups=defaultdict(list)
        for r,v in zip(rows,vals):groups[r["group"]].append(v["exact"])
        out[stage]["all_views"]=sum(all(v) for v in groups.values())
        out[stage]["groups"]=len(groups)
    out.update(inspections=sum(r["inspected"] for r in rows),second_passes=sum(r["passes"]==2 for r in rows),
               corrected=sum(not r["one_shot"]["exact"] and r["interactive"]["exact"] for r in rows),
               regressed=sum(r["one_shot"]["exact"] and not r["interactive"]["exact"] for r in rows),
               blind_repeat=out["one_shot"]["exact"])
    return out


def fit(out,features):
    out.mkdir(exist_ok=True,parents=True)
    train=lawset("train");dev=lawset("dev")
    assert not {r["prompt"] for r in train}&{r["prompt"] for r in dev}
    cache=read_features(features,train+dev)
    objects={text:extract(text) for text in cache}
    expanded=training_states(train)
    labels=sorted({(target_type(a),a[2]) for r in train for a in r["target"] if a[0] not in (INSPECT,REJECT)})
    m=np.load(features/"metadata.npz",allow_pickle=False)
    first=cache[train[0]["prompt"]]
    b=batch_data(expanded,cache,objects,{l:i for i,l in enumerate(labels)})
    write_json(out/"support.json.gz",dict(train=train,dev=dev))
    # No held source is read during fitting or dev-only selection.
    scores=[];start=time.monotonic()
    for seed in SEEDS:
        for mode in MODES:
            name=f"{mode}-{seed}";folder=out/name;folder.mkdir(exist_ok=True)
            torch.manual_seed(seed)
            m0=Head(len(labels),mode,int(m["dim"]),first["gain"])
            opt=torch.optim.AdamW(m0.parameters(),lr=.003,weight_decay=.002)
            rng=np.random.default_rng(seed)
            initial=time.monotonic()
            for step in range(320):
                ix=torch.tensor(rng.integers(len(expanded),size=32))
                sample={k:v[ix] for k,v in b.items()}
                loss=train_loss(m0,sample)
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m0.parameters(),1.)
                opt.step()
            elapsed=time.monotonic()-initial
            cfg=dict(mode=mode,seed=seed,dim=int(m["dim"]),ffn_width=int(m["ffn_width"]),labels=labels,
                     train_examples=len(train),expanded=len(expanded),steps=320,batch=32,lr=.003,rank=4)
            write_json(folder/"config.json",cfg)
            save_file({k:v.detach().contiguous() for k,v in m0.state_dict().items()},str(folder/"head.safetensors"))
            m0.eval()
            records=evaluate(m0,labels,dev,cache,objects)
            write_json(folder/"dev.json.gz",records)
            stats=aggregate(records)
            write_json(folder/"fit.json",dict(train_seconds=elapsed,dev=stats,
                       parameter_count=sum(p0.numel() for p0 in m0.parameters()),final_loss=float(loss.detach())))
            print(name,stats["one_shot"]["exact"],stats["interactive"]["exact"],"/",len(dev),round(elapsed,2),flush=True)
            if mode!="closed":
                scores.append((-stats["one_shot"]["exact"],mode!="pointer",seed,name))
    selected=min(scores)[-1]
    write_json(out/"selection.json",dict(selected=selected,rule="dev one-shot functional exact; prefer frozen pointer then smaller seed"))
    export(out/selected,out/"head.bin")
    print("Selected",selected,"after",round(time.monotonic()-start,1),"s",flush=True)


def check_write(path,value,replay):
    if replay:
        import json
        assert load_json(path)==json.loads(json.dumps(value)),path
    else:write_json(path,value)


def test(out,features,replay=False,floating=None):
    from experiments.native_modality_v9.bench.panel import cases
    rows=cases()
    cache=read_features(features,rows)
    objects={text:extract(text) for text in cache}
    selected=load_json(out/"selection.json")["selected"]
    check_write(out/"test-source.json.gz",rows,replay)
    report={}
    for seed in SEEDS:
        for mode in MODES:
            name=f"{mode}-{seed}"
            model,labels=load(out/name)
            records=evaluate(model,labels,rows,cache,objects)
            check_write(out/name/"held.json.gz",records,replay)
            stats=aggregate(records)
            for label,pred in (("external",lambda r:r["author"]=="kimi"),("compositions",lambda r:r["composition"]),
                               ("event_relation",lambda r:any(a[0]==3 for a in r["target"])),
                               ("ambiguous",lambda r:r["ambiguous"])):
                inds=[i for i,r in enumerate(rows) if pred(r)]
                stats[label]=aggregate([records[i] for i in inds])
            report[name]=stats
            print(name,stats["one_shot"]["exact"],stats["interactive"]["exact"],"/",len(rows),flush=True)
    if floating is not None:
        model,labels=load(out/selected)
        full=evaluate(model,labels,rows,read_features(floating,rows),objects)
        quant=load_json(out/selected/"held.json.gz")
        check_write(out/"float-held.json.gz",full,replay)
        report["quantization"]=dict(float=aggregate(full),quantized=aggregate(quant),
             packet_matches=sum(x["first"]==y["first"] for x,y in zip(full,quant)),
             gained=sum(not x["one_shot"]["exact"] and y["one_shot"]["exact"] for x,y in zip(full,quant)),
             lost=sum(x["one_shot"]["exact"] and not y["one_shot"]["exact"] for x,y in zip(full,quant)))
    check_write(out/"summary.json",dict(fits=report,selected=selected),replay)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["fit","test","replay"])
    p.add_argument("--out",required=True,type=Path);p.add_argument("--features",type=Path,required=True)
    p.add_argument("--float-features",type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    if a.stage=="fit":fit(a.out,a.features)
    else:test(a.out,a.features,a.stage=="replay",a.float_features)
