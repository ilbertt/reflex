"""Resumable single-GPU study. All model choices precede final generation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

V3=Path(__file__).resolve().parents[1]
V2=V3.parent/"native_modality_v2"
V1=V3.parent/"native_modality_v1"
WORK=Path(os.environ.get("REFLEX_V3_WORK","/tmp/reflex-v3"))
BASE=Path(os.environ.get("REFLEX_V1_CACHE","/tmp/reflex-v1"))/"qwen"
CORPUS=V3/".runs/combined.jsonl"
RESULT=V3/"results"
PY=sys.executable
SEEDS=(42,91,137)
METHODS=("direct","progressive","assembly")

def obj(path):
    return json.loads(path.read_text())
def write(path,d):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
def call(*args):
    print("RUN",*(str(x) for x in args),flush=True)
    subprocess.run([PY,*map(str,args)],cwd=V3,check=True)
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def evaluate(label,model,method,split,folder,cap,*,singleton=False):
    logfile=RESULT/folder/(label+".jsonl")
    summary=logfile.with_suffix(".summary.json")
    if not summary.exists():
        if logfile.exists():
            # Preserve a partial attempt before restarting an interrupted batch.
            logfile.rename(logfile.with_name(logfile.stem+f".partial-{time.time_ns()}.jsonl"))
        args=[V3/"study.py","evaluate","--backbone",BASE,"--adapter",model,"--corpus",CORPUS,
              "--arm","assembly" if method=="assembly" else "native","--split",split,"--out",logfile,"--cap",cap]
        if singleton:args+=["--batch",1,"--limit",6]
        call(*args)
    result=obj(summary)
    if result["corpus_sha256"]!=sha(CORPUS) or result["raw_sha256"]!=sha(logfile):raise ValueError("stale evaluation")
    return result
def bounds():
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    allrows=[json.loads(line) for line in CORPUS.read_text().splitlines()]
    max_native=max(len(r["native"])+1 for r in allrows)
    max_text=max(len(r)+1 for r in tokenizer([x["assembly"] for x in allrows],add_special_tokens=False)["input_ids"])
    cap=max(384,64*((max(max_native,max_text)+63)//64))
    values=dict(cap=cap,max_native_reference=max_native,max_assembly_reference=max_text,corpus_sha256=sha(CORPUS))
    path=RESULT/"response-budget.json"
    if path.exists() and obj(path)!=values:raise ValueError("response budget or corpus changed")
    write(path,values)
    return cap
def train(label,method,seed,until,*,parent=None,replay=None):
    out=WORK/"models"/label
    if not (out/"adapter.pt").is_file():
        args=[V2/"train.py","--backbone",BASE,"--corpus",CORPUS,"--method",method,"--seed",seed,
              "--until",until,"--out",out]
        if parent:args+=["--resume",parent,"--replay",replay]
        else:
            args+=["--save-at",600]
            if seed==42:args+=["--token-snapshot",65000]
            if (out/"step-600/adapter.pt").is_file():args+=["--resume",out/"step-600"]
        call(*args)
    data=obj(out/"training.json")
    if data["steps"]!=until or data["corpus_sha256"]!=sha(CORPUS) or data["method"]!=method or data["seed"]!=seed:
        raise ValueError(f"{label}: stale training metadata")
    compact={k:v for k,v in data.items() if k not in ("history","backbone","resume")}
    history=data["history"]
    compact["padded_input_tokens"]=sum(r["padded_input_tokens"] for r in history)
    compact["learning_curve"]=[dict(step=r["step"],loss=r["loss"],target_tokens=r["target_tokens"]) for r in history if r["step"]%50==0]
    compact["adapter_checkpoint_sha256"]=sha(out/"adapter.pt")
    write(RESULT/"training"/(label+".json"),compact)
    return out
def export(label,model):
    path=V3/"adapters"/(label+".safetensors")
    if not path.exists():call(V1/"export_adapter.py",model,path,"--backbone",BASE)
    return path
def training(cap):
    for seed in SEEDS:
        for method in METHODS:
            label=f"{method}-{seed}"
            model=train(label,method,seed,1000)
            for tag,checkpoint in (("600",model/"step-600"),("1000",model)):
                evaluate(label+"-"+tag,checkpoint,method,"validation","validation",cap)
            if seed==42:evaluate(label+"-tokens",model/"token-match",method,"validation","validation",cap)
def selection(cap):
    ranks=[]
    for method in METHODS[:2]:
        score=obj(RESULT/"validation"/f"{method}-42-1000.summary.json")["overall"]
        ranks.append((-score["passed"],score["mean_active_forwards"],method))
    method=min(ranks)[2];name=method+"-42";model=WORK/"models"/name
    wb=obj(RESULT/"validation"/(name+"-1000.summary.json"))["cohorts"]["workbench"]
    study=dict(primary_checkpoint=1000,live_method=method,live_model=name,
               seed42_validation_ranking=sorted(ranks),workbench_validation=wb)
    export(name,model)
    other="direct" if method=="progressive" else "progressive"
    export(other+"-42",WORK/"models"/(other+"-42"))
    if wb["passed"]<wb["tasks"]:
        rows=[json.loads(line) for line in CORPUS.read_text().splitlines()]
        pool=[r for r in rows if r["id"].startswith("wb.") and r["split"]=="train"]
        path=WORK/"workbench-replay.jsonl"
        with path.open("w") as f:
            for _ in range(24):
                for row in pool:print(json.dumps(row,separators=(",",":")),file=f)
        extra="workbench-"+name
        enriched=train(extra,method,42,1300,parent=model,replay=path)
        out=evaluate(extra,enriched,method,"validation","validation",cap)
        export(extra,enriched)
        study.update(enriched_model=extra,enriched_validation=out["cohorts"]["workbench"],unique_workbench_replay=len(pool))
    write(RESULT/"selection.json",study)
def final(cap):
    study=obj(RESULT/"selection.json")
    for seed in SEEDS:
        for method in METHODS:
            name=f"{method}-{seed}"
            model=WORK/"models"/name
            evaluate(name,model,method,"test","final",cap)
            if seed==42:evaluate(name,model,method,"test","latency",cap,singleton=True)
    if "enriched_model" in study:
        name=study["enriched_model"]
        evaluate(name,WORK/"models"/name,study["live_method"],"test","secondary",cap)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("training","selection","final","all"));a=p.parse_args()
    if obj(RESULT/"corpus-manifest.json")["corpus_sha256"]!=sha(CORPUS):raise ValueError("corpus differs from preregistered manifest")
    cap=bounds()
    for name,fn in (("training",training),("selection",selection),("final",final)):
        if a.phase in ("all",name):fn(cap)
