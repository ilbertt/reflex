"""Run locked auxiliary arms and both fresh workbench demonstrations after primary scoring."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
V3=Path(__file__).resolve().parents[1]
def main(args):
    result=V3/"results"
    selection=json.loads((result/"selection.json").read_text())
    if len(list((result/"final").glob("*.summary.json")))!=9:
        raise ValueError("primary evaluation is incomplete")
    def run(*cmd):
        print("RUN",*cmd,flush=True)
        subprocess.run([sys.executable,*map(str,cmd)],cwd=V3,check=True)
    corpus=V3/".runs/combined.jsonl"
    binder=V3/".runs/binding/binder.safetensors"
    if not (V3/".runs/binding-challenge/metrics.json").exists():
        run("-m","binding.challenge","evaluate","--backbone",args.backbone,"--model",binder,"--out",V3/".runs/binding-challenge")
    for mode,key in (("primary","live_model"),("enriched","enriched_model")):
        if key not in selection:continue
        output=result/"demos"/mode
        if not (output/"summary.json").exists():
            run("workbench/demo.py","--backbone",args.backbone,"--binder",binder,"--adapter",V3/"adapters"/(selection[key]+".safetensors"),
                "--corpus",corpus,"--out",output)
        run("workbench/replay.py","--corpus",corpus,"--out",output)
    wording=V3/".runs/workbench-wording.jsonl"
    run("workbench/requests.py","--corpus",corpus,"--out",wording)
    output=result/"wording-demo"
    if not (output/"summary.json").exists():
        run("workbench/demo.py","--backbone",args.backbone,"--binder",binder,"--adapter",V3/"adapters"/(selection["live_model"]+".safetensors"),
            "--corpus",wording,"--out",output,"--ids","wb.user.calculator","wb.user.drawing","wb.user.files")
    run("workbench/replay.py","--corpus",wording,"--out",output)
    patch_output=result/"patch-study"
    if not (patch_output/"summary.json").exists():
        creator=selection.get("enriched_model",selection["live_model"])
        run("workbench/patch_study.py","run","--corpus",corpus,"--backbone",args.backbone,
            "--adapter",V3/"adapters"/(selection["live_model"]+".safetensors"),
            "--creator",V3/"adapters"/(creator+".safetensors"),"--out",patch_output,
            "--export",V3/"adapters/observed-block-42.safetensors","--checkpoint-dir",args.work/"models/observed-block-42")
    run("workbench/patch_study.py","replay","--corpus",corpus,"--out",patch_output)
    run("coverage/experiment.py","run","--source",corpus,"--work",args.work/"coverage","--backbone",args.backbone)
    run("infra/collect.py","--work",args.work)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--work",type=Path,default=Path(os.environ.get("REFLEX_V3_WORK","/tmp/reflex-v3")))
    p.add_argument("--backbone",type=Path,default=Path(os.environ.get("REFLEX_V1_CACHE","/tmp/reflex-v1"))/"qwen")
    main(p.parse_args())
