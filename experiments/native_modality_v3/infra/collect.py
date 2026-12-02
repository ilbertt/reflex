"""Fingerprint all resumable checkpoints and collect portable research evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

V3=Path(__file__).resolve().parents[1]
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(path,d):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
def collect(work):
    results=V3/"results"
    items=[]
    for path in sorted(work.rglob("adapter.pt")):
        name=path.relative_to(work)
        info=dict(path=str(name),size=path.stat().st_size,sha256=sha(path))
        training=path.with_name("training.json")
        if training.exists():
            data=json.loads(training.read_text())
            info["training_sha256"]=sha(training)
            if path.parent.name=="token-match":
                label=path.parent.parent.name+"-tokens"
                write(results/"training"/(label+".json"),{k:v for k,v in data.items() if k not in ("history","backbone","resume")})
            if path.parent.name.startswith("historical-"):
                write(results/"training"/(path.parent.name+".json"),{k:v for k,v in data.items() if k not in ("history","backbone","resume")})
        items.append(info)
    for sub in ("binding-eval","binding-challenge"):
        src=V3/".runs"/sub
        if not src.is_dir():continue
        dst=results/("binding" if sub=="binding-eval" else "binding-challenge")
        dst.mkdir(parents=True,exist_ok=True)
        for f in src.iterdir():
            if f.suffix in (".json",".jsonl"):shutil.copyfile(f,dst/f.name)
    (V3/"adapters").mkdir(exist_ok=True)
    shutil.copyfile(V3/".runs/binding/binder.safetensors",V3/"adapters/binder.safetensors")
    shutil.copyfile(V3/".runs/binding/training.json",results/"binding/training.json")
    exports=[dict(path=str(p.relative_to(V3)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted((V3/"adapters").glob("*.safetensors"))]
    write(results/"checkpoints.json",dict(checkpoints=items,exports=exports))
    print("Inventoried",len(items),"optimizer checkpoints and",len(exports),"exports.")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--work",required=True,type=Path)
    collect(p.parse_args().work)
