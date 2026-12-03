"""Secondary frozen-policy pointer comparison and controlled semantic interventions."""
import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path
import random
import re
import time

import numpy as np
from safetensors.numpy import save_file,load_file
from experiments.native_modality_v4.controller_codec import request_features
from . import corpus as c
from .model import Emitter, observed_numbers, TOKENS
from .study import score, totals, write, zip_json, unz

ROLES=("threshold","batch","deadline")
ROWS=(5,8,11)
MODES=("original","range","relational")
NUMBER=re.compile(r"\d+(?:\.\d+)?")


def augmented(train):
    """Change only numeric literals, retaining all original words, ordering and quantity roles."""
    rng=random.Random(77895)
    out=[]
    for row in train:
        old=c.Law(**row["law"])
        new=replace(old,threshold=rng.choice((3,11,45,95,170)) if old.gate!=10 else 0,
                    batch=rng.choice((5,18,31,37)),deadline=rng.choice((40,60,88,100)))
        repl={getattr(old,k):getattr(new,k) for k in ROLES}
        def rewrite(m):
            tail=row["prompt"][m.end():].lstrip()
            sec=tail.startswith("seconds")
            val=round(float(m[0])*(1000 if sec else 1))
            amount=repl[val]
            return f"{amount/1000:g}" if sec else str(amount)
        out.append(dict(**{k:v for k,v in row.items() if k not in ("law","prompt")},
                        law=asdict(new),prompt=NUMBER.sub(rewrite,row["prompt"])))
    return out


def fresh():
    out=[]
    rng=random.Random(91305)
    for i in range(48):
        gate=(10,5,6)[i%3]
        law=c.Law(1+(i//3)%3,gate,0 if gate==10 else (3,17,95,170)[(i//3)%4],
                  (9,33,38,51)[i//12],(39,59,75,91)[i//12],(4,5,7)[(i//3)%3])
        pref=c.PREFERRED[law.preferred]
        lo=c.duration(law.batch,("s","ms")[i%2])
        hi=c.duration(law.deadline,("ms","s")[i%2])
        cap=law.threshold
        cond={10:"interactive requests have all cleared",5:f"resident memory stays within {cap} MiB",
              6:f"consumed CPU time stays within {cap} ms"}[gate]
        if i%2:
            parts=[f"Send {pref} jobs to the front immediately.",f"For other jobs wait until {lo} has elapsed and {cond}.",
                   f"At {hi} from arrival lift every hold.",f"React to arrival, timer, completion, resource change or {c.EVENT[law.extra]}."]
        else:
            parts=[f"Expedite the {pref} class immediately.",f"Make the rest accumulate for {lo}, releasing only if {cond}.",
                   f"Count {hi} from submission as an absolute cut-off for any deferral.",
                   f"Signal on new work, timer, task return, resource availability and {c.EVENT[law.extra]}."]
        rng.shuffle(parts)
        rev=(i//3)%2
        out.append(dict(id=f"fresh.{i:02}",cohort="fresh",revision=rev,law=asdict(law),
                        prompt=("Change my rule. " if rev else "")+" ".join(parts)))
    return out


def bank_features(prompt):
    bank=observed_numbers(prompt)
    tokens=TOKENS.findall(prompt.casefold())
    units=[tokens[i+1] if i+1<len(tokens) else "" for i,tok in enumerate(tokens) if tok[0].isdecimal()]
    units=[0 if u in ("s","sec","secs","second","seconds","ms","millisecond","milliseconds") else 1 if u=="mib" else 2 for u in units]
    if len(bank)!=len(units):
        raise ValueError("unrepresentable input numeric literal")
    values=np.asarray([r[0] for r in bank])
    rows=[]
    for i,val in enumerate(values):
        same=np.array(units)==units[i]
        # Continuous ordering features include all and unit-matched observations.
        # Nothing in these features names batch, cap, deadline, or preferred work.
        extra=list(np.eye(3)[units[i]])+[np.log1p(val)/6]
        for group in (values,values[same]):
            extra.extend([sum(group<val)/len(group),sum(group>val)/len(group),
                          val/max(1,max(group)),float(val==min(group)),float(val==max(group))])
        rows.append(np.array(extra,np.float32))
    return bank, np.array(rows)


def fit(archive,root):
    support=augmented(archive["train"])
    zip_json(root/"range-training.json.gz",support)
    zip_json(root/"fresh.json.gz",fresh())
    for seed in c.SEEDS:
        w=load_file(str(root.parent/f"typed-{seed}"/"adapter.safetensors"))
        for mode in MODES[1:]:
            xs,ys=[],[]
            for row in support:
                bank,extra=bank_features(row["prompt"])
                raw=np.array([b[1] for b in bank])
                proj=np.maximum(0.,raw@w["ptr_projection"])
                if mode=="relational":
                    proj=np.c_[proj,extra]
                xs.extend(np.c_[proj,np.ones(len(bank),np.float32)])
                ys.extend([[float(v==row["law"][r]) for r in ROLES] for v,_ in bank])
            x,y=np.array(xs),np.array(ys,np.float32)
            gram=x.T@x
            gram.flat[::len(gram)+1]+=.08
            save_file({"ptr_weights":np.linalg.solve(gram,x.T@y)},str(root/f"{mode}-{seed}.safetensors"))


def predict(emitter, weights, mode, row):
    # Reuse the frozen primary projection, numeric packet logits and event bindings.
    # An unresolved pointer never silently acquires an operand.
    if mode=="original":
        return emitter(row["prompt"],row["revision"])[0]
    bank,extra=bank_features(row["prompt"])
    raw=np.array([b[1] for b in bank])
    proj=np.maximum(0.,raw@emitter.w["ptr_projection"])
    if mode=="relational":
        proj=np.c_[proj,extra]
    choices=(np.c_[proj,np.ones(len(bank),np.float32)]@weights).argmax(0)
    # Determine the model's actual pointer-use decisions from its readout, preserving
    # every fixed or learned literal. Do not infer input roles using the oracle.
    from .model import language,hidden,PTR
    logits=(hidden(language(row["prompt"],row["revision"],emitter.w),emitter.w["projection"])@emitter.w["readout"])[0]
    offset=0
    use={}
    for i,cl in enumerate(emitter.classes):
        value=cl[0] if len(cl)==1 else cl[int(logits[offset:offset+len(cl)].argmax())]
        if len(cl)>1:
            offset+=len(cl)
        if value==PTR:
            use[i]=True
    packets,_=emitter(row["prompt"],row["revision"])
    for j,idx in enumerate(ROWS):
        if 5*idx+2 in use:
            packets[idx][2]=bank[choices[j]][0]
    return packets


def audit(root,stage):
    archive=unz(root.parent/"corpus.json.gz")
    if stage=="fit":
        root.mkdir(exist_ok=True)
        fit(archive,root)
        return
    if unz(root/"fresh.json.gz")!=fresh() or unz(root/"range-training.json.gz")!=augmented(archive["train"]):
        raise ValueError("secondary corpus drift")
    out={}
    allrows=archive["test"]+fresh()
    for seed in c.SEEDS:
        emitter=Emitter(root.parent/f"typed-{seed}")
        for mode in MODES:
            label=f"{mode}-{seed}"
            weights=load_file(str(root/f"{label}.safetensors"))["ptr_weights"] if mode!="original" else None
            records=[]
            for row in allrows:
                p=predict(emitter,weights,mode,row)
                records.append(dict(id=row["id"],cohort=row["cohort"],packets=p,score=score(row,p)))
            path=root/f"{label}.json.gz"
            if stage=="evaluate":
                zip_json(path,records)
            elif json.loads(json.dumps(records))!=unz(path):
                raise ValueError(label)
            out[label]={k:totals([r for r in records if r["cohort"]==k]) for k in sorted({r["cohort"] for r in records})}
            print(label,"fresh",out[label]["fresh"]["exact"],flush=True)
    label=json.loads((root.parent/"summary.json").read_text())["selected"]
    old=unz(root.parent/label/"test.json.gz")
    controls=dict(events=list(range(23,28)),preferred=[2],gate=[4],threshold=[5],batch=[8],deadline=[11],
                  values=[5,8,11],meaning=[2,4,5,8,11])
    interventions={}
    for key,slots in controls.items():
        rec=[]
        for r in old:
            gold=c.teacher(c.Law(**r["law"]),r["revision"])
            p=r["packets"].copy()
            for j in slots:
                p[j]=gold[j]
            rec.append(dict(id=r["id"],cohort=r["cohort"],packets=p,score=score(r,p)))
        path=root/f"intervention-{key}.json.gz"
        if stage=="evaluate":
            zip_json(path,rec)
        elif json.loads(json.dumps(rec))!=unz(path):
            raise ValueError(key)
        interventions[key]={k:totals([r for r in rec if r["cohort"]==k])["exact"] for k in sorted({r["cohort"] for r in rec})}
    result=dict(temporal=out,interventions=interventions)
    if stage=="evaluate":
        write(root/"summary.json",result)
    elif result!=json.loads((root/"summary.json").read_text()):
        raise ValueError("secondary summary differs")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("fit","evaluate","replay"))
    p.add_argument("--out",type=Path,required=True,help="Primary evidence directory")
    args=p.parse_args()
    audit(args.out/"temporal",args.stage)
