"""Fingerprint resumable training checkpoints and copy their learning curves."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def fingerprint(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def collect(root, results):
    selection=results/"selection.json"
    if selection.is_file():
        plan=json.loads(selection.read_text())
        v2=results.parent
        for label in ("progressive-42-1000","interleaved-42-300","transfer-42"):
            target=v2/"adapters"/(label+".safetensors")
            if not target.is_file():
                subprocess.run([sys.executable,str(v2.parent/"native_modality_v1/export_adapter.py"),
                                plan["paths"][label],str(target),"--backbone",
                                os.environ.get("REFLEX_V2_BACKBONE","/tmp/reflex-v1/qwen")],check=True)
    artifacts=[]
    for path in sorted(root.glob("**/adapter.pt")):
        name=path.relative_to(root)
        row=dict(path=str(name),size_bytes=path.stat().st_size,sha256=fingerprint(path))
        training=path.with_name("training.json")
        if training.exists():
            dest=results/"training"/name.with_name("training.json")
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(training,dest)
            row["training_sha256"]=fingerprint(training)
        artifacts.append(row)
    if not artifacts:
        raise ValueError("no optimizer checkpoints")
    exports=[dict(path=str(p.relative_to(results.parent)),size_bytes=p.stat().st_size,sha256=fingerprint(p))
             for p in sorted((results.parent/"adapters").rglob("*.safetensors"))]
    (results/"checkpoints.json").write_text(json.dumps(dict(checkpoints=artifacts,exports=exports),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--results",type=Path,default=Path(__file__).resolve().parents[1]/"results")
    a=p.parse_args()
    collect(a.root,a.results)
