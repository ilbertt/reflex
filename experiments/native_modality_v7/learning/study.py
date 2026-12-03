"""Fit, execute, select and replay lifecycle programs with a separate behavioral oracle."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from safetensors.numpy import save_file
from experiments.native_modality_v7.lifecycle.device import LifecycleDevice
from . import corpus as c
from .model import (Emitter, cell_targets, fit_heads, fit_pointers, hidden, language, read_base)


def write(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")


def zip_json(path, obj):
    path.write_bytes(gzip.compress(json.dumps(obj,sort_keys=True,separators=(",",":")).encode(),mtime=0))


def unz(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit(root, base_path):
    train = c.rows("train")
    validation = c.rows("validation")
    test = c.rows("test")
    assert len({r["prompt"] for r in train+validation+test}) == len(train+validation+test)
    archive = root / "corpus.json.gz"
    zip_json(archive, {"train":train, "validation":validation, "test":test, "demo":c.demo_cases()})
    base = read_base(base_path)
    start = time.perf_counter()
    x = np.array([language(r["prompt"],r["revision"],base) for r in train])
    common_time = time.perf_counter()-start
    for seed in c.SEEDS:
        rng = np.random.default_rng(seed)
        projection = rng.standard_normal((x.shape[1], 384), dtype=np.float32)
        features = hidden(x, projection)
        for mode in c.MODES:
            start = time.perf_counter()
            targets = [cell_targets(c.teacher(c.Law(**r["law"]),r["revision"]),mode) for r in train]
            readout, classes = fit_heads(features,targets)
            folder = root / f"{mode}-{seed}"
            folder.mkdir(exist_ok=True)
            weights = dict(**base, projection=projection, readout=readout)
            if mode=="typed":
                ptr_projection, ptr_weights = fit_pointers(train,seed)
                weights.update(ptr_projection=ptr_projection,ptr_weights=ptr_weights,
                               ptr_cells=np.array([5*5+2,8*5+2,11*5+2],np.int32))
            save_file({k:np.ascontiguousarray(v) for k,v in weights.items()},str(folder/"adapter.safetensors"))
            write(folder/"codec.json",dict(mode=mode, seed=seed, classes=classes))
            write(folder/"fit.json",dict(training_rows=len(train),frozen_v6_sha256=digest(base_path/"adapter.safetensors"),
                                         common_feature_seconds=common_time,fit_seconds=time.perf_counter()-start,
                                         trainable_readout_scalars=readout.size + (weights["ptr_weights"].size if mode=="typed" else 0),
                                         adapter_bytes=(folder/"adapter.safetensors").stat().st_size))
            print("trained",mode,seed,flush=True)


def reference(law, obs, shape=0):
    kind, _, _, _, _, _, age, _, event, _, _ = obs
    if event not in law.events:
        return False,0,False,-1
    preferred = kind==law.preferred
    gate = obs[law.gate-1]<=law.threshold
    eligible = ((shape==0 and preferred) or age>=law.deadline or
                (gate and (age>=law.batch or (shape==1 and preferred))))
    wake = -1 if eligible else law.batch if gate else law.deadline
    return eligible,int(preferred),False,wake


def probes(law):
    ages = sorted(set((0,law.batch-1,law.batch,law.batch+1,law.deadline-1,law.deadline,law.deadline+1)))
    for event in range(1,8):
        for kind in (1,2,3,4):
            for age in ages:
                for pressure, timing, busy in ((0,0,0),(law.threshold,law.threshold,1),
                                               (law.threshold+1,0,0),(0,law.threshold+1,0),(0,0,1)):
                    yield (kind,2,3,1,pressure,timing,age,0,event,busy,1)


def score(row, packets):
    law = c.Law(**row["law"])
    device = LifecycleDevice()
    if row["revision"]:
        device, _ = device.transaction(c.teacher(c.INITIAL,0))
        assert device
    fresh, receipts = device.transaction(packets)
    dev = fresh or device
    # In a refused replacement the old installed policy continues to execute.
    per = [True]*4
    first = [None]*4
    path=bytearray()
    table={}
    for obs in probes(law):
        want = reference(law,obs,row.get("shape",0))
        got = dev.decide(obs)
        pair=(*want,*got)
        if pair not in table:
            table[pair]=len(table)
        path.append(table[pair])
        for i in range(4):
            if got[i]!=want[i] and per[i]:
                per[i]=False
                first[i]=dict(fields=obs,wanted=want,observed=got)
    event = list(dev.program.events)==law.events
    gold = c.teacher(law,row["revision"])
    operands = [len(packets)>j and packets[j]==gold[j] for j in (5,8,11)]
    return dict(valid=bool(fresh),events=event,eligible=per[0],rank=per[1],retry=per[2],wake=per[3],
                literal=all(operands),correct_literals_wrong_semantics=all(operands) and not (all(per) and event and fresh is not None),
                exact=bool(fresh and event and all(per)), observations=len(path), first_errors=first, receipts=receipts,
                decisions=dict(table=list(table),indices=base64.b64encode(path).decode("ascii")))


def totals(rows):
    measures=("valid","events","eligible","rank","retry","wake","literal","exact","correct_literals_wrong_semantics")
    return dict(n=len(rows),**{m:sum(r["score"][m] for r in rows) for m in measures})


def record(model,r):
    packets,g = model(r["prompt"],r["revision"])
    return dict(**r,packets=packets,generation=g,score=score(r,packets))


def study(root,stage):
    archive = unz(root/"corpus.json.gz")
    # Freeze all textual support and ensure each teacher satisfies the independent oracle.
    for tag in ("train","validation","test"):
        if c.rows(tag)!=archive[tag]:
            raise ValueError(f"{tag} differs from archived corpus")
    candidates = []
    summary = {}
    for mode in c.MODES:
        for seed in c.SEEDS:
            label=f"{mode}-{seed}"
            folder=root/label
            model=Emitter(folder)
            out = {}
            for split in ("validation","test"):
                records=[record(model,r) for r in archive[split]]
                for r in records:
                    if r["generation"]["error"]:
                        assert not r["score"]["valid"]
                path=folder/f"{split}.json.gz"
                if stage=="evaluate":
                    zip_json(path,records)
                else:
                    for current,previous in zip(records,unz(path),strict=True):
                        for key in ("id","prompt","packets","score"):
                            if json.loads(json.dumps(current[key]))!=previous[key]:
                                raise ValueError((label,current["id"],key))
                out[split]=totals(records)
                if split=="test":
                    out["cohorts"]={k:totals([r for r in records if r["cohort"]==k])
                                    for k in sorted({r["cohort"] for r in records})}
                    out["inference_median_ms"]=float(np.median([r["generation"]["generation_ms"] for r in records]))
            if mode!="assembly":
                candidates.append((-out["validation"]["exact"],mode!="typed",c.SEEDS.index(seed),label))
            summary[label]=out
            print(label, out["validation"]["exact"], out["test"]["exact"],flush=True)
    label=min(candidates)[-1]
    model=Emitter(root/label)
    demo={k:record(model,dict(id=k,cohort="live",**v)) for k,v in archive["demo"].items()}
    report=dict(selected=label,fits=summary,live={k:q["score"]["exact"] for k,q in demo.items()})
    if stage=="evaluate":
        write(root/"summary.json",report)
        write(root/"demo.json",demo)
        for kind in ("canonical","independent"):
            initial,rev=(demo[f"{key}_{kind}"] for key in ("initial","revision"))
            write(root/f"pair-{kind}.json",dict(initial=initial["packets"],revision=rev["packets"],
                                               initial_prompt=initial["prompt"],revision_prompt=rev["prompt"],
                                               mode=label.split("-")[0],seed=int(label.split("-")[1])))
    else:
        original=json.loads((root/"summary.json").read_text())
        for data in (report,original):
            for z in data["fits"].values():
                z.pop("inference_median_ms")
        if report!=original:
            raise ValueError("aggregate mismatch")
        saved=json.loads((root/"demo.json").read_text())
        for k,r in demo.items():
            if r["packets"]!=saved[k]["packets"] or r["score"]["exact"]!=saved[k]["score"]["exact"]:
                raise ValueError(("demo",k))
    print("selected",label,report["live"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("fit","evaluate","replay","teacher"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--base",type=Path)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.stage=="fit":
        fit(args.out,args.base)
    elif args.stage=="teacher":
        for tag in ("validation","test"):
            for r in c.rows(tag):
                assert score(r,c.teacher(c.Law(**r["law"]),r["revision"]))["exact"],r["id"]
        print("200 teacher controls passed")
    else:
        study(args.out,args.stage)
