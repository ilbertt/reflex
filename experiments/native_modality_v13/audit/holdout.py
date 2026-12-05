"""Blindly exclude historical action-training examples which encode a final computation."""
import argparse
import hashlib
import json
from pathlib import Path
from experiments.native_modality_v10.learn.corpus import make_program
from experiments.native_modality_v10.learn.oracle import value
from experiments.native_modality_v11.study.experiment import read
from experiments.native_modality_v12.verification.archive import collect,probes
from experiments.native_modality_v12.study.cohorts import all_cases as old_cases
from experiments.native_modality_v12.study.splits import tree
from ..study.panel import cases
from .history import expand

def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest()

def inventory(v10,v11,v12):
    entries=set()
    for pool in collect(v10,v11).values():
        entries.update(pool)
    byid={c["id"]:c for c in old_cases()}
    for c in byid.values():
        if c["rows"]:entries.add((tuple(map(tuple,c["rows"])),tuple(map(tuple,c["prior_slot0"] or ()))))
    for mode in range(7):
        for f in (v12/"study"/str(mode)).glob("*.json.gz"):
            rec=read(f);dep=tuple(map(tuple,byid[rec["id"]]["prior_slot0"] or ()))
            for cand in rec["tx"]["candidates"].values():
                entries.add((tuple(map(tuple,cand["rows"])),dep))
    return entries

def block(v10,v11,v12):
    tests=probes()
    goals=[(c["rows"],c["prior_slot0"],False) for c in cases() if c["rows"]]
    goals.extend((make_program(e,0,0),None,True) for e in ("X Y * X -","X Y - X *","X Y + X *"))
    def sig(rows,z):return tuple(value(rows,x,y,0 if z else a,last) for x,y,a,last in tests)
    trees=set();shapes={False:set(),True:set()}
    for rows,dep,z in goals:
        g=expand(rows,{0:(dep,0)} if dep else {})
        trees.update((tree(rows),tree(g)));shapes[z].add(sig(g,z))
    denied=set()
    for rows,dep in inventory(v10,v11,v12):
        expanded=expand(rows,{0:(dep,0)} if dep else {})
        if tree(rows) in trees or tree(expanded) in trees or any(sig(expanded,z) in shapes[z] for z in (False,True)):
            denied.add(fingerprint(rows))
    return sorted(denied)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("v10","v11","v12","out"):p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--check",action="store_true");a=p.parse_args()
    digest_list=block(a.v10,a.v11,a.v12)
    if a.check:assert json.loads(a.out.read_text())==digest_list
    else:a.out.write_text(json.dumps(digest_list,indent=2)+"\n")
    print(len(digest_list),"distinct historical numerical streams excluded by the conservative screen")
