"""Trace the actual native model/device boundary with text codecs and process launch disabled."""
import argparse
from contextlib import ExitStack
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch
import torch
from . import suite
from .graph_study import GraphModel, emit
from .model_net import Policy
from .model_run import generate
from .model_codec import Assembly
from experiments.native_modality_v4.controller_codec import StorageAssembly
from safetensors.torch import load_file

class Tap:
    def __init__(self,world):
        self.world=world
        self.packets=[]
        self.receipts=[]
    def dump(self):return self.world.dump()
    def step(self,packet):
        if type(packet) not in (list,tuple) or any(type(v) is not int for v in packet):
            raise AssertionError("non-numerical model→device edge")
        result=self.world.step(packet)
        if type(result) is not tuple or any(type(v) is not int for v in result):
            raise AssertionError("non-numerical device→model edge")
        self.packets.append(list(packet));self.receipts.append(list(result))
        return result

def audit(root):
    reports=[]
    cases=suite.cases("test")
    selected={c.cohort:next(x for x in cases if x.cohort==c.cohort) for c in cases}
    for path in sorted(list((root/"models").glob("*-42"))+list((root/"graph").glob("*-42"))):
        with gzip.open(path/"records.json.gz","rt") as f:raw=json.load(f)
        graph=path.parent.name=="graph"
        if graph:
            meta=json.loads((path/"fit.json").read_text());model=GraphModel(160)
            model.load_state_dict(load_file(str(path/"adapter.safetensors")));model.eval()
            bank={h["slot"]:h["generation"]["packets"] for h in raw["helpers"] if h["accepted"]} if meta["mode"]=="factored_typed" else {}
            produce=lambda prompt,w:emit(model,meta,prompt,w)
            orig={r["case"]:r["generation"] for r in raw["rows"]}
        else:
            arm=raw["arm"]
            if arm=="assembly":continue
            bank=raw["bank"] if arm in ("typed","progressive","flat") else {}
            model,_=Policy.load(path/"adapter.safetensors","cpu")
            produce=lambda prompt,w:generate(model,prompt,w,arm)
            orig={r["id"]:r["generation"] for r in raw["panels"]["test/primary"]}
        for c in selected.values():
            tap=Tap(suite.setup(c,bank))
            blocks=[(cls,name) for cls in (Assembly,StorageAssembly) for name in ("parse","line")]
            blocks+=[(json,n) for n in ("dumps","loads","dump","load")]+[(os,"system"),(subprocess,"Popen"),(suite,"teacher"),(suite,"reference_library")]
            with ExitStack() as guard:
                for owner,name in blocks:guard.enter_context(patch.object(owner,name,side_effect=AssertionError("blocked execution path: "+name)))
                result=produce(c.prompt,tap)
            assert result["packets"]==tap.packets==orig[c.key]["packets"]
            assert result["receipts"]==tap.receipts==orig[c.key]["receipts"]
            reports.append(dict(model=path.name,case=c.key,packets=len(tap.packets),
                                digest=hashlib.sha256(json.dumps(tap.packets,separators=(",",":")).encode()).hexdigest()))
    return dict(blocked=["native and v4 assembly codecs","JSON loading and encoding","shell and child process start","offline policy teacher and reference library"],
                verified_trials=len(reports),verified_packets=sum(r["packets"] for r in reports),records=reports)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);a.out.write_text(json.dumps(audit(a.data),sort_keys=True,indent=2)+"\n")
