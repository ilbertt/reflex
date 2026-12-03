"""Measure field accuracy, matched frozen-body substitution, and validation performance from exports."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import torch
from safetensors.torch import load_file
from experiments.native_modality_v5 import suite
from experiments.native_modality_v5.event_abi import A, Op
from . import data
from .legacy import align
from .study import read,SEEDS,MODES,Net,parts,score,setup,emit

def load_cutoffs(body):
    """Recognize a v5 SSA load <= constant edge, independent of fixed node positions."""
    nodes=[];cutoffs=[]
    for p in body:
        if not p:continue
        if p[0]==A.BEGIN:nodes=[None]
        elif p[0]==A.ADD and len(p)>1:
            val=None
            if len(p)==3 and p[1]==Op.RESOURCE and p[2]==1:val=("cpu",)
            if len(p)==3 and p[1]==Op.CONST:val=("constant",p[2])
            if len(p)==4 and p[1]==Op.LE and all(0<=idx<len(nodes) for idx in p[2:]):
                left,right=(nodes[idx] for idx in p[2:])
                if left==("cpu",) and right and right[0]=="constant":cutoffs.append(right[1])
            nodes.append(val)
    return cutoffs

def replay_sections(row,body,regs,bank):
    w=suite.setup(row.case,bank)
    for p in [(A.TX_BEGIN,),*body,*regs,(A.TX_COMMIT,)]:w.step(tuple(map(int,p)))
    return score(row,w)["success"]

def results(root,v5):
    val=[data.Row(c) for c in suite.cases("validation")]
    original=[data.Row(c) for c in suite.cases("test")]
    fresh=data.fresh()
    reports={}; rows=original+fresh
    for seed in SEEDS:
        old={}
        for name in ("typed","factored_inline"):
            d=v5/("graph" if name=="factored_inline" else "models")/f"{name}-{seed}"
            raw=read(d/"records.json.gz")
            if name=="factored_inline":
                start={x["case"]:x["generation"]["packets"] for x in raw["rows"]};bank={}
            else:
                start={x["id"]:x["generation"]["packets"] for x in raw["panels"]["test/primary"]};bank=raw["bank"]
            start.update({r["case"]:r["packets"] for r in read(root/(f"{name}-{seed}.json.gz"))})
            old[name]=start,bank
        for mode in MODES:
            path=root/f"{mode}-{seed}";raw=read(path/"records.json.gz");meta=read(path/"fit.json")
            m=Net();m.load_state_dict(load_file(str(path/"adapter.safetensors")));m.eval()
            # Fixed validation fixture checks: no early stopping or model selection.
            valid_scores=[]
            for row in val:
                w=setup(row);g=emit(m,meta,row.case.prompt,w,row.case.seed)
                valid_scores.append(score(row,w)["success"])
            cohorts={}
            for rec,row in zip(raw,rows,strict=True):
                c=row.case
                assert rec["case"]==c.key
                ref,correct=parts(data.teacher(row,setup(row)))
                predicted,regs=parts(rec["generation"]["resolved"])
                counts=dict(n=1,full=rec["outcome"]["success"],exact_event=rec["exact_events"],
                            exact_association=rec["exact_association"],body_exact=rec["body_exact"],
                            thresholds_expected=len(load_cutoffs(ref)),
                            thresholds_materialized=len(load_cutoffs(predicted)))
                if load_cutoffs(ref):
                    counts["threshold_cases"]=1
                    counts["resource_cutoff_exact"]=load_cutoffs(ref)==load_cutoffs(predicted)
                for k,field in (("event",1),("handler",2),("revision",3)):
                    changed=[list(p) for p in regs]
                    aligned=align(changed,correct,field)
                    for origin,fix in zip(changed,aligned):
                        if field<len(origin):origin[field]=fix[field]
                    counts["oracle_"+k]=replay_sections(row,predicted,changed,{})
                for k,(bodies,bank) in old.items():
                    body,prior_regs=parts(bodies[c.key])
                    counts[k+"_original_bindings"]=replay_sections(row,body,prior_regs,bank)
                    counts[k+"_fresh_bindings"]=replay_sections(row,body,regs,bank)
                    counts[k+"_oracle_bindings"]=replay_sections(row,body,correct,bank)
                for k in (rec["split"],c.cohort,"gate_"+str(c.spec.gate) if rec["split"]=="fresh" else "all_original"):
                    cohort=cohorts.setdefault(k,Counter())
                    cohort.update(counts)
                    cohort["numeric_packets"]+=len(rec["generation"]["packets"])
                    cohort["forward_passes"]+=rec["generation"]["passes"]
                    cohort["nonzero_receipts"]+=sum(p[0]!=0 for p in rec["generation"]["receipts"])
            timing={k:round(median(r["generation"]["construction_seconds"] for r in raw if r["split"]==k)*1000,3)
                    for k in ("fresh","original")}
            trained=sum(p.numel() for p in m.parameters())
            # Shared allocation includes inactive inherited pointer projections and mutually exclusive heads.
            active={"base.query","base.sent","base.term","base.window","base.mix","base.fields"}
            if mode!="joint":active.update(("role","position","roles","verb","event","handler","revision"))
            if mode=="typed":active.add("keys")
            active_params=sum(p.numel() for n,p in m.named_parameters() if any(n==a or n.startswith(a+".") for a in active))
            reports[path.name]=dict(validation_passed=sum(valid_scores),validation_n=len(val),median_gpu_construction_ms=timing,
                allocated_parameters=trained,active_parameter_capacity=active_params,conditions={k:dict(v) for k,v in cohorts.items()})
    return reports

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--v5",type=Path,required=True)
    p.add_argument("--metrics",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
    d=results(a.out,a.v5);a.metrics.write_text(json.dumps(d,sort_keys=True,indent=2)+"\n")
    for k,v in d.items():
        c=v["conditions"]["fresh"]
        print(k,{s:c[s] for s in ("n","full","exact_event","exact_association","resource_cutoff_exact","typed_fresh_bindings","factored_inline_fresh_bindings")})
