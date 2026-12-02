"""Family-support ablation using only previously assigned primary training requests."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

V3=Path(__file__).resolve().parents[1]
V2=V3.parent/"native_modality_v2"
PROBE="v3.delay_display.delta"
DEV="v3.raster_filter.intersect"
FAMILY="delay_display"
ARMS=("direct","assembly")
CONDITIONS=("support","absent")

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def encode(rows):
    return "".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows).encode()

def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n")

def rank(task):
    return hashlib.sha256(("reflex-v3-family-support-v1/"+task["id"]).encode()).digest()

def derive(rows):
    # The caller discards every non-training row before entering the intervention.
    if len(rows)!=632 or any(r["split"]!="train" for r in rows):
        raise ValueError("expected only the frozen 632-row primary training split")
    probe=[r for r in rows if r["template_group"]==PROBE]
    dev=[r for r in rows if r["template_group"]==DEV]
    support=[r for r in rows if r["family"]==FAMILY and r["template_group"]!=PROBE]
    if (len(probe),len(dev),len(support))!=(8,8,40):
        raise ValueError("frozen probe / loss calibration / treatment sizes differ")
    calibration_groups=("v3.event_bank.counter","v3.event_bank.down","v3.raster_filter.toggle","v3.raster_filter.offset")
    fixed=[min((r for r in rows if r["template_group"]==g),key=rank) for g in calibration_groups]
    protected={r["id"] for r in fixed}
    donor_pool=[r for r in rows if r["id"].startswith("v3.") and r["family"]!=FAMILY
                and r["template_group"]!=DEV and r["id"] not in protected]
    donors={}
    # Match native target length first, then assembly source length, then a fixed salt.
    # No model measurement, checker output or final benchmark row enters pairing.
    for src in support:
        choice=min(donor_pool,key=lambda r:(abs(len(r["native"])-len(src["native"])),
                        abs(len(r["assembly"])-len(src["assembly"])),rank(r)))
        donors[src["id"]]=choice
        donor_pool.remove(choice)
    reserved={r["id"] for r in probe+dev+list(donors.values())}
    slots=[r for r in rows if r["id"] not in reserved]
    if len(slots)!=576:
        raise ValueError("unexpected number of training slots")
    support_ids={r["id"] for r in support}
    support_cal=sorted(support,key=rank)[:2]
    allsets={}
    for condition in CONDITIONS:
        train=[(donors.get(r["id"],r) if condition=="absent" else r) for r in slots]
        treatment_controls=support_cal if condition=="support" else [donors[r["id"]] for r in support_cal]
        evaluation=([(r,"delta_probe") for r in probe]+[(r,"trained_common") for r in fixed]+
                    [(r,"trained_treatment") for r in treatment_controls])
        ids={r["id"] for r in train}
        if len(train)!=len(ids) or not all(r["id"] in ids for r in fixed+treatment_controls):
            raise ValueError("duplicate training row or missing positive control")
        for key in ("id","prompt","code_sha256","template_group"):
            if {r[key] for r in train}&{r[key] for r in probe+dev}:
                raise ValueError(f"probe or loss calibration leakage by {key}")
        allsets[condition]=dict(training=train+[dict(r,split="validation",cohort="loss_only") for r in dev],
                                scoring=[dict(r,split="test",cohort=c) for r,c in evaluation])
    a,b=([r for r in allsets[c]["training"] if r["split"]=="train"] for c in CONDITIONS)
    if sum(x["id"]!=y["id"] for x,y in zip(a,b,strict=True))!=40:
        raise ValueError("support intervention changed the wrong number of rows")
    plan=dict(source_train_sha256=hashlib.sha256(encode(rows)).hexdigest(),
              source_train_rows=len(rows),train_slots=len(slots),common_slots=len(slots)-len(support),changed_slots=len(support),
              probe_ids=[r["id"] for r in probe],validation_only_ids=[r["id"] for r in dev],
              calibration_common_ids=[r["id"] for r in fixed],calibration_support_ids=[r["id"] for r in support_cal],
              replacements=[dict(slot=i,support=r["id"],absent=donors[r["id"]]["id"]) for i,r in enumerate(a) if r["id"] in support_ids],
              corpora={condition:{kind:hashlib.sha256(encode(group)).hexdigest() for kind,group in sets.items()}
                       for condition,sets in allsets.items()})
    return allsets,plan

def build(source,work,*,freeze=False):
    with source.open() as handle:
        rows=[r for r in map(json.loads,handle) if r["split"]=="train"]
    sets,design=derive(rows)
    frozen=Path(__file__).with_name("manifest.json")
    if freeze:
        if frozen.exists():
            raise ValueError("manifest is already frozen")
        save(frozen,design)
    elif design!=json.loads(frozen.read_text()):
        raise ValueError("derived design differs from the frozen manifest")
    work.mkdir(parents=True,exist_ok=True)
    for condition,group in sets.items():
        for kind,samples in group.items():
            dest=work/f"{condition}-{kind}.jsonl"
            buf=encode(samples)
            if dest.exists() and dest.read_bytes()!=buf:
                raise ValueError(f"different prior corpus exists: {dest}")
            if not dest.exists():dest.write_bytes(buf)
    return design

def eligibility(result):
    selected=json.loads((result/"selection.json").read_text())["live_model"]
    assessments={}
    for label in (selected,"assembly-42"):
        path=result/"validation"/(label+"-1000.jsonl")
        with path.open() as f: rows=list(map(json.loads,f))
        if not rows or any(r["split"]!="validation" for r in rows):
            raise ValueError("eligibility accepts validation attempts only")
        assessments[label]=rows
    failures={k:{r["id"] for r in rec if not r["passed"]} for k,rec in assessments.items()}
    novelty=[r["id"] for r in assessments[selected] if r["cohort"] in ("unfamiliar","composition") and not r["passed"]]
    shared=sorted(set.intersection(*failures.values()))
    return dict(triggered=bool(novelty or shared),selected_native=selected,incomplete_novelty_ids=sorted(novelty),
                shared_validation_failure_ids=shared)

def call(*args):
    print("RUN",*args,flush=True)
    subprocess.run([sys.executable,*map(str,args)],cwd=V3,check=True)

def summarize(out):
    cases={}
    cells={}
    for method in ARMS:
        for cond in CONDITIONS:
            label=f"{method}-{cond}"
            summary=json.loads((out/(label+".summary.json")).read_text())
            rec=list(map(json.loads,(out/(label+".jsonl")).read_text().splitlines()))
            if sha(out/(label+".jsonl"))!=summary["raw_sha256"] or any(r["split"]!="test" for r in rec):
                raise ValueError("incomplete or changed coverage log")
            probe={r["id"]:r["passed"] for r in rec if r["cohort"]=="delta_probe"}
            controls=Counter(r["cohort"] for r in rec)
            if len(probe)!=8 or controls!=dict(delta_probe=8,trained_common=4,trained_treatment=2):
                raise ValueError("incorrect diagnostic panel")
            cases[label]=probe
            cells[label]=dict(probe_pass=summary["cohorts"]["delta_probe"]["passed"],probe_n=8,
                              calibration={k:summary["cohorts"][k] for k in ("trained_common","trained_treatment")},
                              probe=summary["cohorts"]["delta_probe"])
    effects={}
    for method in ARMS:
        a,b=cases[method+"-support"],cases[method+"-absent"]
        if a.keys()!=b.keys():raise ValueError("unpaired probe IDs")
        effects[method]=dict(support_only=[k for k in sorted(a) if a[k] and not b[k]],
                             absent_only=[k for k in sorted(a) if b[k] and not a[k]],
                             support_minus_absent=sum(a.values())-sum(b.values()))
    return dict(seed=42,updates=600,probe_template=PROBE,conditions=cells,paired_effects=effects)

def run(a):
    condition=eligibility(a.results)
    out=a.results/"coverage"
    save(out/"eligibility.json",condition)
    if not condition["triggered"]:
        print("No preregistered validation trigger; skipped.")
        return
    design=build(a.source,a.work)
    cap=json.loads((a.results/"response-budget.json").read_text())["cap"]
    for method in ARMS:
        for treatment in CONDITIONS:
            label=f"{method}-{treatment}"
            model=a.work/"models"/label
            corpus=a.work/(treatment+"-training.jsonl")
            if not (model/"adapter.pt").exists():
                call(V2/"train.py","--backbone",a.backbone,"--corpus",corpus,"--method",method,
                     "--seed",42,"--until",600,"--out",model)
            trained=json.loads((model/"training.json").read_text())
            if (trained["steps"],trained["method"],trained["seed"],trained["corpus_sha256"])!=(600,method,42,sha(corpus)):
                raise ValueError(f"training checkpoint mismatch: {label}")
            save(out/(label+".training.json"),{k:v for k,v in trained.items() if k not in ("history","backbone","resume")}
                 |dict(checkpoint_sha256=sha(model/"adapter.pt"),
                       padded_input_tokens_total=sum(r["padded_input_tokens"] for r in trained["history"])))
            log=out/(label+".jsonl");summary=log.with_suffix(".summary.json")
            scoring=a.work/(treatment+"-scoring.jsonl")
            if not summary.exists():
                if log.exists():log.rename(log.with_name(log.stem+f".partial-{time.time_ns()}.jsonl"))
                call(V3/"study.py","evaluate","--backbone",a.backbone,"--corpus",scoring,
                     "--arm","assembly" if method=="assembly" else "native","--adapter",model,
                     "--split","test","--cap",cap,"--out",log)
            if json.loads(summary.read_text())["corpus_sha256"]!=design["corpora"][treatment]["scoring"]:
                raise ValueError("evaluation corpus digest differs")
    save(out/"metrics.json",summarize(out))

def replay(a):
    out=a.results/"coverage"
    status=json.loads((out/"eligibility.json").read_text())
    if not status["triggered"]:
        print("Skipped coverage experiment.");return
    build(a.source,a.work)
    for cond in CONDITIONS:
        call(V3/"study.py","replay","--corpus",a.work/(cond+"-scoring.jsonl"),
             *[out/f"{method}-{cond}.jsonl" for method in ARMS])
    if summarize(out)!=json.loads((out/"metrics.json").read_text()):
        raise ValueError("coverage aggregate changed")
    print("Replayed four diagnostic cells, 32 probe attempts and 24 positive controls.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("run","replay","build"))
    p.add_argument("--source",type=Path,default=V3/".runs/combined.jsonl")
    p.add_argument("--work",type=Path,default=Path(os.environ.get("REFLEX_V3_WORK","/tmp/reflex-v3"))/"coverage")
    p.add_argument("--backbone",type=Path,default=Path(os.environ.get("REFLEX_V1_CACHE","/tmp/reflex-v1"))/"qwen")
    p.add_argument("--results",type=Path,default=V3/"results")
    a=p.parse_args()
    a.work=a.work.resolve();a.source=a.source.resolve();a.results=a.results.resolve();a.backbone=a.backbone.resolve()
    if a.phase=="run":run(a)
    elif a.phase=="replay":replay(a)
    else:build(a.source,a.work)
