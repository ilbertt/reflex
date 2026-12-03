"""Fixed-weight, CPU-only perturbations of typed object and earlier-node features."""
import argparse
from contextlib import contextmanager, nullcontext
import gzip
import json
from pathlib import Path
from unittest.mock import patch
import torch

from . import suite
from .controller import save
from .model_codec import KEY
from .model_net import Policy
from .model_run import generate, guard, learned_bank


@contextmanager
def change_inputs(model,mode):
    if mode=="unchanged":
        yield
        return
    original=model.output
    def output(h,bank,nodes,arm,gold=None):
        if mode in ("mask_metadata","both"):
            bank=bank.clone()
            bank[...,:KEY//2]=0
        if mode in ("rotate_predecessors","both"):
            nodes=nodes.clone()
            # Preserve argument 0, the set of occupied nodes and all features.
            # Cyclically shift occupied positive node representations by one.
            live=nodes[0,0].any(-1).nonzero().flatten()
            live=live[live>0]
            if len(live)>1:
                nodes[:,:,live]=nodes[:,:,live.roll(1)].clone()
        return original(h,bank,nodes,arm,gold)
    with patch.object(model,"output",side_effect=output):
        yield


def without_timing(value):
    if isinstance(value,dict):return {k:without_timing(v) for k,v in value.items() if k!="seconds"}
    if isinstance(value,list):return [without_timing(v) for v in value]
    return value


def run(folder):
    model,cfg=Policy.load(folder/"adapter.safetensors","cpu")
    if (cfg["arm"],cfg["seed"],cfg["coverage"])!=("typed",42,"full") or "warm_request" in cfg:
        raise ValueError("fixed input ablation requires the full-support seed-42 scratch typed model")
    with gzip.open(folder/"records.json.gz","rt") as f:raw=json.load(f)
    bank,helpers=learned_bank(model,"typed")
    baseline=[r["generation"] for r in raw["panels"]["test/primary"]]
    if {str(k):[list(p) for p in v] for k,v in bank.items()}!=raw["bank"]:
        raise ValueError("CPU and published object banks differ")
    record={};summary={};base={}
    for mode in ("unchanged","mask_metadata","rotate_predecessors","both"):
        rows=[]
        with change_inputs(model,mode), guard("typed"):
            for case,old in zip(suite.cases("test"),baseline,strict=True):
                world=suite.setup(case,bank)
                with patch.object(suite,"teacher",side_effect=AssertionError),patch.object(suite,"reference_library",side_effect=AssertionError):
                    g=generate(model,case.prompt,world,"typed")
                score=suite.verify(case,world)
                if mode=="unchanged":base[case.key]=(g,score)
                rows.append(dict(case=case.key,cohort=case.cohort,generation=g,execution=score,
                    same_packets_as_cpu_base=g["packets"]==base[case.key][0]["packets"],same_score_as_cpu_base=score==base[case.key][1],
                    same_packets_as_gpu_primary=g["packets"]==old["packets"],same_receipts_as_gpu_primary=g["receipts"]==old["receipts"]))
        record[mode]=rows
        summary[mode]=dict(n=len(rows),passed=sum(r["execution"]["success"] for r in rows),
            same_packets_as_cpu_base=sum(r["same_packets_as_cpu_base"] for r in rows),
            same_score_as_cpu_base=sum(r["same_score_as_cpu_base"] for r in rows),
            same_packets_as_gpu_primary=sum(r["same_packets_as_gpu_primary"] for r in rows),
            same_receipts_as_gpu_primary=sum(r["same_receipts_as_gpu_primary"] for r in rows),
            base_only=[r["case"] for r in rows if base[r["case"]][1]["success"] and not r["execution"]["success"]],
            intervention_only=[r["case"] for r in rows if not base[r["case"]][1]["success"] and r["execution"]["success"]],
            cohorts={c:sum(r["execution"]["success"] for r in rows if r["cohort"]==c) for c in sorted({r["cohort"] for r in rows})})
    return record,summary

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--model",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--check",action="store_true");a=p.parse_args();torch.set_num_threads(1)
    records,summary=run(a.model)
    if a.check:
        with gzip.open(a.out/"records.json.gz","rt") as f:expected=json.load(f)
        if without_timing(records)!=without_timing(expected) or summary!=json.loads((a.out/"summary.json").read_text()):
            raise ValueError("fixed-weight ablation predictions differ")
    else:
        a.out.mkdir(parents=True,exist_ok=True)
        save(a.out/"records.json.gz",records);save(a.out/"summary.json",summary)
    print({k:v["passed"] for k,v in summary.items()})
