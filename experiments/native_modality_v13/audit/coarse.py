"""Audit the stronger abstraction used to group historical action-policy learning trajectories."""
import argparse
import hashlib
import json
from pathlib import Path
from experiments.native_modality_v10.learn.corpus import make_program
from ..guidance.train import structure
from ..study.panel import cases
from .history import expand

def coarse_sha(k):return hashlib.sha256(("reflex-v13-topology-v1/"+k).encode()).hexdigest()

def compile_masks(training):
    primary={c["group"]:(c["rows"],c["prior_slot0"],c["cohort"]) for c in cases() if c["rows"]}
    for name,e in zip("PQR",("X Y * X -","X Y - X *","X Y + X *"),strict=True):
        primary["sequence-"+name]=(make_program(e,0,0),None,"memory")
    mask=set();report={}
    for name,(rows,dep,cohort) in primary.items():
        raw=structure(rows);flat=structure(expand(rows,{0:(dep,0)} if dep else {}))
        for st in (raw,flat):mask.add(coarse_sha(st))
        report[name]=dict(cohort=cohort,tree=raw,expanded_tree=flat,train_matches=training["train_structures"].get(raw,[]),
                          dev_matches=training["dev_structures"].get(raw,[]))
    return sorted(mask),report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--audit",type=Path,required=True);p.add_argument("--check",action="store_true");a=p.parse_args()
    train=json.loads((Path(__file__).resolve().parents[1]/"guidance/training.json").read_text())
    block,review=compile_masks(train)
    for path,obj in ((a.out,block),(a.audit,review)):
        if a.check:assert json.loads(path.read_text())==obj
        else:path.write_text(json.dumps(obj,indent=2,sort_keys=True)+"\n")
    print("Precommitted",len(block),"unlabelled topology exclusions.")
