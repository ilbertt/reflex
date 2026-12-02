"""Fresh exports, an independent deterministic optimization repeat and a new workbench generation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

V3=Path(__file__).resolve().parents[1]
V2=V3.parent/"native_modality_v2"
def obj(p):return json.loads(p.read_text())
def run(*a):
    print("CLEAN",*map(str,a),flush=True)
    subprocess.run([sys.executable,*map(str,a)],cwd=V3,check=True)
def main(a):
    a.out.mkdir(parents=True,exist_ok=False)
    corpus=V3/".runs/combined.jsonl"
    corpus.parent.mkdir(exist_ok=True)
    run("corpus/build.py","--check","--out",V3/".runs/fresh.jsonl")
    run("workbench/build.py","--out",V3/".runs/workbench.jsonl")
    run("study.py","freeze","--new",V3/".runs/fresh.jsonl","--workbench",V3/".runs/workbench.jsonl",
        "--out",corpus,"--manifest",V3/"results/corpus-manifest.json","--check")
    run("infra/verify_exports.py","--backbone",a.backbone,"--work",a.work,"--binder",a.binder,"--corpus",corpus,"--out",a.out/"exports.json")
    original=a.work/"models/direct-42/token-match"
    steps=obj(original/"training.json")["steps"]
    run(V2/"train.py","--method","direct","--seed",42,"--until",steps,"--backbone",a.backbone,
        "--corpus",corpus,"--out",a.out/"pilot")
    run(V2/"infra/same_training.py",original,a.out/"pilot","--out",a.out/"determinism.json")
    selection=obj(V3/"results/selection.json")
    variants=[("primary",selection["live_model"])]
    if selection.get("enriched_model"):variants.append(("enriched",selection["enriched_model"]))
    eligible=[]
    for phase,model in variants:
        directory=V3/"results/demos"/phase
        for line in obj(directory/"summary.json")["attempts"]:
            if line["creation"] and line["personalization"] and line["model_free"]:
                eligible.append((not bool(line.get("executable")),line["split"]=="train",phase!="primary",line["id"],phase,model))
    if eligible:
        _,_,_,case,phase,model=min(eligible)
    else:
        phase,model=variants[0]
        case=obj(V3/"results/demos"/phase/"summary.json")["attempts"][0]["id"]
    # Deterministic reconstruction uses the original complete request tape; patch eligibility
    # can depend on which earlier creation in the same demo first passed.
    run("workbench/demo.py","--corpus",corpus,"--backbone",a.backbone,"--adapter",V3/"adapters"/(model+".safetensors"),
        "--binder",V3/"adapters/binder.safetensors","--out",a.out/"demo")
    run("workbench/replay.py","--corpus",corpus,"--out",a.out/"demo")
    prior=V3/"results/demos"/phase
    old,new=obj(prior/"summary.json"),obj(a.out/"demo/summary.json")
    if old["attempts"]!=new["attempts"]:raise ValueError("fresh workbench behavioral outcomes differ")
    for item in old["attempts"]:
        first,last=prior/item["id"],a.out/"demo"/item["id"]
        left,right=obj(first/"generation.json"),obj(last/"generation.json")
        generated=left.get("generation",{}).get("ids")
        if generated is None or generated!=right.get("generation",{}).get("ids"):
            raise ValueError(f"{item['id']}: missing or different clean output IDs")
        for filename in ("program.rabi","program.bin","patched.rabi","before.png","after.png"):
            if (first/filename).is_file() or (last/filename).is_file():
                if (first/filename).read_bytes()!=(last/filename).read_bytes():raise ValueError(f"{item['id']}: {filename} differs")
    (a.out/"repeat.json").write_text(json.dumps(dict(phase=phase,anchor_case=case,model=model,attempts=old["attempts"]),indent=2)+"\n")
    print("Clean generation and workbench replay matched",len(old["attempts"]),"cases.")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("work","binder","out"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--backbone",required=True)
    main(p.parse_args())
