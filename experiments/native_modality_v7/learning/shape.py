"""Variable-length numerical dataflow control. Separate from primary checkpoint selection."""
import argparse
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
from . import corpus as c
from .model import Emitter, PAD, cell_targets, fit_heads, fit_pointers, hidden, language, read_base
from .study import score, totals, write,zip_json,unz


def teacher(law,rev,shape):
    program=c.teacher(law,rev)
    if shape==0:
        return program
    # In the relaxed form, (preferred AND gate) adds one node instead of
    # unrestricted preferred bypass. Without any bypass the deadline/gate OR
    # already computes eligibility. Drop the now-redundant outer OR entirely.
    shift=1 if shape==1 else -1
    change=([[2,6,3,6],[2,7,14,13]] if shape==1 else [])
    eligible=15 if shape==1 else 13
    tail=[[2,1,1],[2,1,0],[2,9,3,15+shift,16+shift],[2,4,15+shift,16+shift],
          [2,9,6,8,11],[2,1,-1],[2,9,eligible,20+shift,19+shift],
          [3,eligible,17+shift,18+shift,21+shift]]
    return program[:14]+change+tail+program[23:]


def cases(split):
    train=c.rows("train")
    valid=c.rows("validation")
    test=c.rows("test")
    out=[]
    for i in range(240 if split=="train" else 48):
        r=(train[i] if split=="train" else (test[i//2] if i%2 else valid[i//2])).copy()
        law=c.Law(**r["law"])
        shape=i%3
        name=c.PREFERRED[law.preferred]
        held=split!="train" and i%2
        forms=(
            (f"Rank {name} first and bypass both batching and pressure for it.",f"The {name} class skips every hold.",
             f"Give {name} top rank and let it through both restrictions.",f"Expedite {name} regardless of load and age."),
            (f"Rank {name} first; it bypasses batching only and must respect pressure.",f"The {name} class skips the batch floor only when capacity permits.",
             f"Give {name} top rank and waive its batch wait, but keep the pressure test.",f"Put {name} first and let it skip the wait if the availability check passes."),
            (f"Rank {name} first; bypass neither batching nor pressure.",f"The {name} class skips no checks and only gains priority.",
             f"Give {name} top rank but keep both restrictions.",f"Even the first-ranked {name} class obeys the same age and availability checks as everyone else."))
        prior=next(c.clauses(law,f,"ms")[0] for f in range(5) if c.clauses(law,f,"ms")[0] in r["prompt"])
        r.update(id=f"shape.{split}.{i:03}",shape=shape,cohort="independent" if held else "matched",
                 prompt=r["prompt"].replace(prior,forms[shape][3 if held else (i//3)%3]))
        out.append(r)
    return out


def fit(root,base_path):
    root.mkdir(exist_ok=True)
    train=cases("train")
    base=read_base(base_path)
    x=np.array([language(r["prompt"],r["revision"],base) for r in train])
    seed=42
    projection=np.random.default_rng(seed).standard_normal((x.shape[1],384),dtype=np.float32)
    features=hidden(x,projection)
    for mode in c.MODES:
        target=[cell_targets(teacher(c.Law(**r["law"]),r["revision"],r["shape"]),mode) for r in train]
        length=max(map(len,target))+(1 if mode=="assembly" else 5)
        labels=[y+["<stop>" if mode=="assembly" else PAD]*(length-len(y)) for y in target]
        readout,classes=fit_heads(features,labels)
        w=dict(**base,projection=projection,readout=readout)
        if mode=="typed":
            pp,pw=fit_pointers(train,seed)
            w.update(ptr_projection=pp,ptr_weights=pw,ptr_cells=np.array([27,42,57],np.int32))
        f=root/mode
        f.mkdir(exist_ok=True)
        save_file({k:np.ascontiguousarray(v) for k,v in w.items()},str(f/"adapter.safetensors"))
        write(f/"codec.json",dict(mode=mode,seed=seed,classes=classes))
    zip_json(root/"corpus.json.gz",dict(train=train,test=cases("test")))


def evaluate(root,stage):
    test=cases("test")
    archive=unz(root/"corpus.json.gz")
    if test!=archive["test"] or cases("train")!=archive["train"]:
        raise ValueError("variable shape corpus changed")
    result={}
    for mode in c.MODES:
        emitter=Emitter(root/mode)
        rec=[]
        for r in test:
            law=c.Law(**r["law"])
            gold=teacher(law,r["revision"],r["shape"])
            if not score(r,gold)["exact"]:
                raise AssertionError(("teacher",r["id"]))
            p,g=emitter(r["prompt"],r["revision"])
            s=score(r,p)
            # Ignore values that identify specific requests when checking topology.
            def topology(code):
                return [[*row[:2]] if row[:2] in ([2,1],[2,2]) else
                        [row[0]] if row and row[0] in (1,4) else row for row in code]
            rec.append(dict(**r,packets=p,error=g["error"],score=s,topology=topology(p)==topology(gold)))
        path=root/mode/"records.json.gz"
        if stage=="evaluate":
            zip_json(path,rec)
        elif json.loads(json.dumps(rec))!=unz(path):
            raise ValueError(mode)
        result[mode]={}
        for cohort in ("matched","independent"):
            sub=[r for r in rec if r["cohort"]==cohort]
            result[mode][cohort]=dict(**totals(sub),topology=sum(r["topology"] for r in sub))
    if stage=="evaluate":
        write(root/"summary.json",result)
    elif result!=json.loads((root/"summary.json").read_text()):
        raise ValueError("shape summary differs")
    print(result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("fit","evaluate","replay"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--base",type=Path)
    args=p.parse_args()
    root=args.out/"shape"
    if args.stage=="fit":
        fit(root,args.base)
    else:
        evaluate(root,args.stage)
