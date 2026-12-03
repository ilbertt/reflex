"""Fit comparable paired semantic readouts, test actual policy executions and replay receipts."""
import argparse
from dataclasses import asdict, replace
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
from safetensors.numpy import load_file, save_file

from experiments.native_modality_v7.learning.corpus import Law, teacher, SEEDS
from experiments.native_modality_v7.learning.model import Emitter, observed_numbers, language, hidden, cell_targets
from experiments.native_modality_v7.learning.study import score, totals, write, zip_json, unz
from experiments.native_modality_v7.edits.model import Editor, materialize
from experiments.native_modality_v7.edits.study import initial
from experiments.native_modality_v7.edits import corpus as edit_support
from . import corpus
from .quantities import normalize

ROLES=("threshold","batch","deadline")
MODES=("control","paired")
SLOTS={"class":[2],"gate":[4],"threshold":[5],"batch":[8],"deadline":[11],"events":list(range(23,28))}


def ridge(x,y,delta,weight,reg):
    """Minimize squared target error and equivalent-view prediction disagreement."""
    if len(delta):
        x=np.concatenate((x,weight**.5*delta))
        y=np.concatenate((y,np.zeros((len(delta),y.shape[1]),np.float32)))
    if len(x)<x.shape[1]:
        gram=x@x.T
        gram.flat[::len(gram)+1]+=reg
        return x.T@np.linalg.solve(gram,y)
    gram=x.T@x
    gram.flat[::len(gram)+1]+=reg
    return np.linalg.solve(gram,x.T@y)


def pointer_targets(row):
    bank=observed_numbers(normalize(row["prompt"]))
    targets=[]
    for value,features in bank:
        role=next((i for i,k in enumerate(ROLES) if row["law"][k]==value),3)
        targets.append((role,features))
    assert len({k for k,_ in targets})==len(targets)
    return targets


def fit(root, v7):
    root.mkdir(exist_ok=True,parents=True)
    data=corpus.panels()
    zip_json(root/"corpus.json.gz",data)
    train=data["train"]
    target=np.array([cell_targets(teacher(Law(**r["law"]),r["revision"]),"typed") for r in train])
    sample_banks=[pointer_targets(r) for r in train]
    index=0
    pairs=[]
    for first,second in zip(sample_banks[::2],sample_banks[1::2]):
        a={r:index+i for i,(r,_) in enumerate(first)}
        index+=len(first)
        b={r:index+i for i,(r,_) in enumerate(second)}
        index+=len(second)
        pairs.extend((a[r],b[r]) for r in sorted(set(a)&set(b)))
    left,right=np.asarray(pairs).T
    flat=[k for row in sample_banks for k in row]
    roles=np.asarray([r for r,_ in flat])
    raw=np.array([f for _,f in flat])
    wanted=(roles[:,None]==np.arange(3)[None,:]).astype(np.float32)
    # Train class-conditional lexical prototypes in equal numbers for each numerical role.
    # These directions label mentions at fit time only. At inference they are ordinary weights.
    signals=np.array([raw[roles==i].mean(0)-raw[roles!=i].mean(0) for i in range(4)])
    signals/=np.linalg.norm(signals,axis=1,keepdims=True).clip(min=1e-6)
    for seed in SEEDS:
        base=v7/"learning"/f"typed-{seed}"
        src=load_file(str(base/"adapter.safetensors"))
        codec=json.loads((base/"codec.json").read_text())
        categories=codec["classes"]
        y=np.concatenate([target[:,i,None]==np.array(opts)[None,:] for i,opts in enumerate(categories) if len(opts)>1],axis=1).astype(np.float32)
        assert all(set(np.unique(target[:,i]))==set(opts) for i,opts in enumerate(categories))
        start=time.perf_counter()
        x=hidden(np.stack([language(normalize(r["prompt"]),r["revision"],src) for r in train]),src["projection"])
        p=src["ptr_projection"].copy()
        p[:,:8]=np.concatenate((signals.T,-signals.T),axis=1)*8
        h=np.maximum(0.,raw@p)
        h=np.c_[h,np.ones(len(h),np.float32)]
        shared=time.perf_counter()-start
        for mode in MODES:
            tic=time.perf_counter()
            # Both arms build identical matrices. Zero weight supplies a matched compute control.
            weight=1.0 if mode=="paired" else 0.
            fit_w=dict(src)
            fit_w.update(readout=ridge(x,y,x[::2]-x[1::2],weight,.035),ptr_projection=p,
                         ptr_weights=ridge(h,wanted,h[left]-h[right],weight,.08))
            out=root/f"{mode}-{seed}"
            out.mkdir(exist_ok=True)
            save_file({k:np.ascontiguousarray(v) for k,v in fit_w.items()},str(out/"adapter.safetensors"))
            write(out/"codec.json",codec)
            write(out/"fit.json",dict(seed=seed,arm=mode,laws=len(train)//2,requests=len(train),
                  quantity_mentions=len(flat),role_pairs=len(left),readout_coefficients=fit_w["readout"].size,
                  ptr_coefficients=fit_w["ptr_weights"].size,learned_prototypes=4,
                  shared_features_s=shared,fit_s=time.perf_counter()-tic,
                  base_sha256=hashlib.sha256((base/"adapter.safetensors").read_bytes()).hexdigest()))
            print("trained",out.name,flush=True)


def evaluate_one(model,row,normalized):
    prompt=normalize(row["prompt"]) if normalized else row["prompt"]
    packets,meta=model(prompt,row["revision"])
    outcome=score(row,packets)
    law=Law(**row["law"])
    g=teacher(law,row["revision"])
    fields={name:all(len(packets)>i and packets[i]==g[i] for i in indexes) for name,indexes in SLOTS.items()}
    bank=[v for v,_ in observed_numbers(prompt)]
    required={law.batch,law.deadline}
    if law.gate!=10:
        required.add(law.threshold)
    return dict(id=row["id"],group=row["group"],dialect=row["dialect"],held=row["held"],error=meta["error"],
                packets=packets,score=outcome,fields=fields,bank=bank,bank_complete=required.issubset(bank))


def summary(rows):
    return dict(**totals(rows),bank_complete=sum(r["bank_complete"] for r in rows),
                valid_but_wrong=sum(r["score"]["valid"] and not r["score"]["exact"] for r in rows),
                field_exact={k:sum(r["fields"][k] for r in rows) for k in SLOTS})


def publish(root,stem,obj,replay):
    path=root/stem
    if replay:
        old=unz(path) if path.suffix==".gz" else json.loads(path.read_text())
        assert old==json.loads(json.dumps(obj)),stem
    elif path.suffix==".gz":
        zip_json(path,obj)
    else:
        write(path,obj)


def diagnostics(v7, selected):
    original=Emitter(v7/"learning/typed-42")
    law=Law(1,10,0,20,5000,4)
    gold=teacher(law,0)
    words0=corpus.REGRESSION
    modes={"raw":(original,words0),"numeric_spelling":(original,normalize(words0)),
           "unit_only":(original,words0.replace("five seconds","5000 ms")),
           "canonical":(original,corpus.v7_form(law,[0]*4,"ms",(0,1,2,3),0)),
           "selected":(selected,normalize(words0))}
    out={}
    for name,(model,text) in modes.items():
        packets,_=model(text,0)
        row=dict(law=asdict(law),revision=0)
        variants={"actual":[],"class":SLOTS["class"],"condition":SLOTS["gate"],"batch":SLOTS["batch"],
                  "deadline":SLOTS["deadline"],"threshold":SLOTS["threshold"],"subscriptions":SLOTS["events"],
                  "all_values":[5,8,11],"class_condition_values":[2,4,5,8,11],"all":[2,4,5,8,11,*SLOTS["events"]]}
        results={}
        for label,idx in variants.items():
            patched=[g if i in idx else p for i,(g,p) in enumerate(zip(gold,packets,strict=True))]
            results[label]=score(row,patched)["exact"]
        out[name]=dict(prompt=text,observed_values=[v for v,_ in observed_numbers(text)],packets=packets,interventions=results)
    return out


def edit_and_ambiguity(v7,selected):
    from experiments.native_modality_v7.lifecycle.device import LifecycleDevice
    ambiguity=[]
    for prompt in corpus.AMBIGUOUS:
        p,meta=selected(normalize(prompt),0)
        fresh,receipts=LifecycleDevice().transaction(p)
        ambiguity.append(dict(prompt=prompt,packets=p,accepted=fresh is not None,receipts=receipts,error=meta["error"]))
    # Six test requests, paired prior-state observations and an independent behavioral oracle.
    from experiments.native_modality_v7.edits.study import result
    panel=[r for r in edit_support.records(False) if r["id"] in {"1-0","1-3","2-0","2-3","4-0","4-3"}]
    editor=Editor(v7/"edits/editor-42")
    rows=[]
    for row in panel:
        for leg in (0,1):
            for name,m in (("editor",editor),("whole",selected)):
                rows.append(dict(method=name,**result(row,leg,name,m)))
    return dict(ambiguous=ambiguity,edits=rows)


def evaluate(root,v7,replay):
    archive=unz(root/"corpus.json.gz")
    assert archive==corpus.panels()
    selection=[]
    figures={}
    for seed in SEEDS:
        for mode in ("v7","normalized",*MODES):
            key=f"{mode}-{seed}"
            model=Emitter(root/key if mode in MODES else v7/"learning"/f"typed-{seed}")
            val=[evaluate_one(model,r,mode!="v7") for r in archive["validation"]]
            publish(root,f"{key}-validation.json.gz",val,replay)
            figures[key]=dict(validation=summary(val))
            if mode in MODES:
                selection.append((-figures[key]["validation"]["exact"],mode!="paired",SEEDS.index(seed),key))
    selected=min(selection)[-1]
    publish(root,"selection.json",{"selected":selected},replay)
    for key in figures:
        mode,seed=key.split("-")
        model=Emitter(root/key if mode in MODES else v7/"learning"/f"typed-{seed}")
        for split in ("test","kimi"):
            rows=[evaluate_one(model,r,mode!="v7") for r in archive[split]]
            figures[key][split]=summary(rows)
            if split=="test":
                figures[key]["by_view"]={str(i):summary([r for r in rows if r["dialect"]==i]) for i in (2,3,4)}
                figures[key]["by_composition"]={str(i):summary([r for r in rows if r["held"]==i]) for i in (True,False)}
                figures[key]["all_three_wordings"]=sum(all(r["score"]["exact"] for r in grouped)
                    for _,grouped in itertools.groupby(rows,key=lambda r:r["group"]))
            publish(root,f"{key}-{split}.json.gz",rows,replay)
        print(key,figures[key]["validation"]["exact"],figures[key]["test"]["exact"],figures[key]["kimi"]["exact"],flush=True)
    model=Emitter(root/selected)
    diag=diagnostics(v7,model)
    probes=edit_and_ambiguity(v7,model)
    publish(root,"diagnostics.json.gz",diag,replay)
    publish(root,"ambiguity-edit.json.gz",probes,replay)
    report=dict(selected=selected,fits=figures,regression={k:dict(bank=v["observed_values"],delta=v["interventions"],
                  class_id=v["packets"][2][2],gate=v["packets"][4][2],batch=v["packets"][8][2],deadline=v["packets"][11][2]) for k,v in diag.items()},
                ambiguous_installations=sum(r["accepted"] for r in probes["ambiguous"]),
                edit_passes={m:sum(r["exact"] for r in probes["edits"] if r["method"]==m) for m in ("editor","whole")})
    publish(root,"summary.json",report,replay)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","evaluate","replay"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--v7",type=Path,required=True)
    a=p.parse_args()
    if a.stage=="fit":
        fit(a.out,a.v7)
    else:
        evaluate(a.out,a.v7,a.stage=="replay")
