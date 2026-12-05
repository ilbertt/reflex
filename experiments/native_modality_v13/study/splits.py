"""Audit evaluation trees and wording against released historical scopes."""
import argparse
from pathlib import Path
from experiments.native_modality_v10.learn.oracle import typed
from experiments.native_modality_v11.study.experiment import read,write
from experiments.native_modality_v12.verification.archive import collect
from experiments.native_modality_v12.study.splits import tree
from experiments.native_modality_v12.study.cohorts import all_cases as v12_cases
from experiments.native_modality_v11.bench.panel import cases as v11_cases
from .panel import cases
def audit(v10,v11,v12):
    pools=collect(v10,v11)
    old={c["id"]:c for c in v12_cases()}
    def add(part,c,rows):
        if rows and typed(rows,c["prior_slot0"]):
            context=c["prior_slot0"] if any(r[0]==12 for r in rows) else None
            pools[part][tuple(map(tuple,rows)),tuple(map(tuple,context or []))]=c["id"]
    for c in old.values():add("v12_reference",c,c["rows"])
    for f in sorted(v12.glob("study/[0-9]*/*.json.gz")):
        tx=read(f)["tx"]; c=old[f.name.split(".json.gz")[0]]
        for r in tx["candidates"].values():add("v12_proposals",c,r["rows"])
        if tx["selected"]:add("v12_installed",c,tx["selected"]["rows"])
    trees={part:{(tree(r),tree(dep)) for r,dep in objects} for part,objects in pools.items()}
    text={p:set() for p in ("train","development","earlier")}
    for file in ("learn/corpus.json.gz","learn/link/corpus.json.gz"):
        data=read(v10/file)
        for k,key in (("train","train"),("dev","development"),("held","earlier")):
            text[key].update(i["prompt"].casefold().strip() for i in data.get(k,[]))
    for c in list(old.values())+v11_cases()+read(v10/"learn/held.json")+read(v10/"learn/secondary-panel.json"):
        text["earlier"].add(c["prompt"].strip().casefold())
    results={}
    for c in cases():
        rows=c["rows"]; target=(tree(rows),tree(c["prior_slot0"]))
        overlap=[k for k,found in trees.items() if rows and target in found]
        wording=[k for k,found in text.items() if c["prompt"].strip().casefold() in found]
        results[c["id"]]=dict(graph_available=bool(rows),matched_scopes=overlap,wording=wording,
            unseen_support=bool(rows) and not {"train","development"}.intersection(overlap),
            unseen_archive=bool(rows) and not overlap)
    return dict(records=results,pool_sizes={k:len(v) for k,v in pools.items()},
        convention="Rooted computation tree with literal abstraction, canonical commutative inputs and bound-callee tree. Identical trees do not guarantee identical literal values or equal eager-overflow behavior.")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("v10","v11","v12","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();write(a.out,audit(a.v10,a.v11,a.v12))
