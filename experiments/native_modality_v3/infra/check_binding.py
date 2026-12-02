"""Fresh CPU selector inference on the procedural and handwritten GPU evaluation cases."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
V3=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(V3))
import torch
from binding.dataset import generate
from binding.selector import load
from binding.study import evaluate_one
from binding.challenge import PANEL,execute
from edit_control import Fixture

def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]

def main(capture):
    torch.set_num_threads(2)
    model=load(V3/"adapters/binder.safetensors","cpu")
    output=V3/"results/reproduction";summary={}
    with tempfile.TemporaryDirectory() as work:
        for directory,cases,score,keys in (
            ("binding",generate("test"),evaluate_one,("id","ids","exact","state_sha256","destination_correct","handle_correct")),
            ("binding-challenge",PANEL,execute,("name","ids","exact","state_sha256","role_exact"))):
            session=Fixture(Path(work)/(directory+".sqlite"))
            observed=[]
            for case in cases:
                current=score(session,case,"pointer",model,None)
                observed.append({k:current[k] for k in keys})
            encoded="".join(json.dumps(r,separators=(",",":"))+"\n" for r in observed)
            if capture:
                output.mkdir(exist_ok=True,parents=True)
                (output/(directory+"-cpu.jsonl")).write_text(encoded)
            else:
                gpu=records(V3/"results"/directory/"pointer.jsonl")
                stored=records(output/(directory+"-cpu.jsonl"))
                for a,b,c in zip(observed,gpu,stored,strict=True):
                    if a!=c or any(a[k]!=b[k] for k in keys):raise ValueError(f"{directory}: CPU/GPU actions differ")
            summary[directory]=dict(cases=len(observed),exact=sum(r["exact"] for r in observed),
                                    sha256=hashlib.sha256(encoded.encode()).hexdigest())
    dest=output/"cpu-binding.json"
    if capture:dest.write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    elif summary!=json.loads(dest.read_text()):raise ValueError("CPU binding counts changed")
    print(summary)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--capture",action="store_true")
    main(p.parse_args().capture)
