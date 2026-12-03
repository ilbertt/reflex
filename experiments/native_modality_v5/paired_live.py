"""Use training-style wording for the same four live workloads; disclose this as an intent intervention."""
import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path
import torch

from . import suite
from .suite_cases import wording
from .model_net import Policy
from .model_run import generate, guard
from .model_codec import MEMORY
from .graph_study import GraphModel, emit, functional_digest
from safetensors.torch import load_file

def run(root,output,device,replay):
    summary={}
    for section in ("models","graph"):
        for folder in sorted((root/section).iterdir()):
            if not folder.name.endswith("-42"):continue
            path=output/(folder.name+".json.gz")
            with gzip.open(folder/"records.json.gz","rt") as f:raw=json.load(f)
            if section=="models":
                arm=raw["arm"];bank=raw["bank"] if arm in MEMORY else {}
                model,config=Policy.load(folder/"adapter.safetensors",device)
                def call(prompt,w):
                    with guard(arm):return generate(model,prompt,w,arm)
            else:
                meta=json.loads((folder/"fit.json").read_text())
                model=GraphModel(160);model.load_state_dict(load_file(str(folder/"adapter.safetensors")))
                model=model.to(device).eval()
                bank={h["slot"]:h["generation"]["packets"] for h in raw["helpers"] if h["accepted"]} if meta["mode"]=="factored_typed" else {}
                call=lambda prompt,w:emit(model,meta,prompt,w)
            demos=[]
            for c in suite.cases("demo"):
                paired=replace(c,prompt=wording(c.spec,1))
                demos.append(suite.live(paired,call,bank))
            if replay:
                with gzip.open(path,"rt") as f:original=json.load(f)
                if functional_digest(demos)!=functional_digest(original):raise ValueError(folder.name)
            else:
                with gzip.open(path,"wt") as f:json.dump(demos,f,separators=(",",":"))
            summary[folder.name]=[dict(case=d["case"],original_initial=o["initial"],paired_initial=d["initial"],original_success=o["success"],
                                      paired_change=d["changed"],paired_success=d["success"],pending=d["pending_at_change"],
                                      preserved=d["preserved_jobs"],rollback=d["rollback"]) for d,o in zip(demos,raw["demos"],strict=True)]
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cuda");p.add_argument("--replay",action="store_true");p.add_argument("--metrics",type=Path)
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    d=run(a.data,a.out,a.device,a.replay)
    if a.metrics:a.metrics.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print("Paired wording live suites",len(d))
