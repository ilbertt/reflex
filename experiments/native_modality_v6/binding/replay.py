"""Reproduce actual device behavior and separately measure fresh CPU neural decisions."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
from unittest.mock import patch
import torch
from safetensors.torch import load_file
from experiments.native_modality_v5 import suite,graph_study as g
from experiments.native_modality_v5.model_run import guard
from . import data
from .device import BindingDevice
from .net import Net,MODES
from .study import SEEDS,read,save,score,compare,setup,parts,interventions,emit,sha

def test_rows():
    return [(s,r) for s,rows in (("original",[data.Row(c) for c in suite.cases("test")]),("fresh",data.fresh())) for r in rows]

def same(g,r):
    return all(g[k]==v for k,v in r.items() if k!="construction_seconds")

def verify_new(folder):
    meta=read(folder/"fit.json")
    assert meta["adapter_sha256"]==sha(folder/"adapter.safetensors")
    raw=read(folder/"records.json.gz")
    model=Net();model.load_state_dict(load_file(str(folder/"adapter.safetensors")));model.eval()
    counts=Counter();differences=[]
    for (split,row),r in zip(test_rows(),raw,strict=True):
        c=row.case
        assert (r["split"],r["case"],r["prompt"],r["seed"])==(split,c.key,c.prompt,c.seed)
        w=setup(row);scope=BindingDevice(w,c.prompt,c.seed);rec=r["generation"]
        assert [list(scope.step(p)) for p in rec["packets"]]==rec["receipts"]
        assert score(row,w)==r["outcome"]
        assert all(r[k]==v for k,v in interventions(row,rec).items())
        counts["recorded_cases"]+=1;counts["recorded_packets"]+=len(rec["packets"])
        counts["recorded_functional_correct"]+=r["outcome"]["success"]
        counts["oracle_functional_correct"]+=r["assisted"]["reference"]
        # The only legal host input during inference consists of the request,
        # numerical catalog and the chosen world. Stop text codecs and offline teachers.
        alt=setup(row);rotated=setup(row)
        with ExitStack() as stack:
            for owner,name in ((suite,"teacher"),(suite,"reference_library"),(data,"teacher"),(json,"dumps"),(json,"loads"),(subprocess,"Popen")):
                stack.enter_context(patch.object(owner,name,side_effect=AssertionError("non-native inference path")))
            pred=emit(model,meta,c.prompt,alt,c.seed)
            other=emit(model,meta,c.prompt,rotated,c.seed^0x8679)
        assert all(type(v) is int for p in pred["packets"] for v in p)
        equal=same(pred,rec)
        eq_score=score(row,alt)==r["outcome"]
        counts["cpu_exact_actions"]+=equal;counts["cpu_same_outcomes"]+=eq_score
        counts["relocated_canonical_actions_match"]+=pred["resolved"]==other["resolved"]
        counts["relocated_outcomes_match"]+=score(row,alt)==score(row,rotated)
        if not equal or not eq_score:differences.append(dict(case=c.key,actions=equal,score=eq_score))
    assert compare(raw)==read(folder/"summary.json")
    return dict(counts=dict(counts),changed=differences)

def verify_old(root,v5):
    out={}
    for seed in SEEDS:
        for mode in ("direct","typed","assembly","factored_inline"):
            name=f"{mode}-{seed}";bank={}
            if mode=="typed":bank=read(v5/"models"/name/"records.json.gz")["bank"]
            rows=read(root/(name+".json.gz"))
            event=association=ok=0
            for c,row in zip(data.fresh(),rows,strict=True):
                assert row["case"]==c.case.key
                w=suite.setup(c.case,bank);gold=parts(data.teacher(c,setup(c)))[1]
                assert [list(w.step(p)) for p in row["packets"]]==row["receipts"]
                actual=score(c,w);assert actual==row["score"]
                regs=parts(row["packets"])[1]
                ez=sorted(p[1] for p in gold)==sorted(p[1] for p in regs if len(p)>=2)
                az=sorted(map(tuple,regs))==sorted(map(tuple,gold))
                assert (ez,az)==(row["exact_events"],row["exact_association"])
                ok+=actual["success"];event+=ez;association+=az
            out[name]=dict(n=len(rows),passed=ok,exact_events=event,exact_association=association)
    assert out==read(root/"baseline.json")
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--v5",type=Path,required=True)
    p.add_argument("--metrics",type=Path,required=True);p.add_argument("--strict",action="store_true");a=p.parse_args()
    torch.set_num_threads(1)
    result=dict(corpus=data.audit(),prior=verify_old(a.out,a.v5),runs={})
    assert result["corpus"]==read(a.out/"corpus.json")
    for seed in SEEDS:
        for mode in MODES:
            name=f"{mode}-{seed}"
            result["runs"][name]=verify_new(a.out/name)
            print(name,result["runs"][name]["counts"],flush=True)
    a.metrics.parent.mkdir(parents=True,exist_ok=True)
    a.metrics.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    if a.strict and any(x['changed'] for x in result['runs'].values()):raise SystemExit("CPU neural prediction disagreements")
