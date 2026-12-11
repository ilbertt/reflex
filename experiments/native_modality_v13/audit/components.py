"""Refit feature ablations on the historical split; compare action ranking in identical contexts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import platform
import subprocess
import tempfile
import numpy as np
from ..guidance import train as fit
from experiments.native_modality_v11.study.experiment import read,write

def run(history):
    here=Path(__file__).resolve().parents[1];exp=here.parent
    with tempfile.TemporaryDirectory() as work:
        lib=Path(work)/"features.so"
        flags=["-dynamiclib","-fuse-ld=lld"] if platform.system()=="Darwin" else ["-shared"]
        subprocess.run(["clang","-fPIC",*flags,"-O2","-DREFLEX13_FEATURES_ONLY","-I",exp/"native_modality_v10/machine",
                        "-I",exp/"native_modality_v11","-I",exp/"native_modality_v12/discovery",here/"guidance/policy.c","-o",lib],check=True)
        data,versions,families,removed,inventory=fit.dataset(history,lib)
    x,y,structure,prompts=zip(*data,strict=True);X=np.stack(x);Y=np.array(y,dtype="f")
    ver=read(here/"guidance/training.json")
    dev=np.array([fit.dev_group(t) for t in structure]);assert dev.sum()==ver["dev"]
    subsets={"whole":(0,122),"graph_origin":(48,97),"graph_only":(48,79),"prompt_only":(0,48),
             "without_feedback":(0,97),"feedback_only":(97,122)}
    all_stats={}
    for name,(start,stop) in subsets.items():
        masked=np.zeros_like(X);masked[:,start:stop]=X[:,start:stop]
        stats={}
        for seed in (13,37,73):
            accuracy,weights=fit.train(seed,masked,Y,prompts,dev)
            W,b,w,d=weights;scores=np.maximum(0,masked@W.T+b)@w+d
            groups=defaultdict(list)
            for i in np.flatnonzero(dev):groups[(prompts[i],X[i,97:].tobytes())].append(i)
            paired=[]
            for ids in groups.values():
                if len(ids)<2 or max(Y[ids])==min(Y[ids]):continue
                ranked=max(ids,key=lambda i:scores[i])
                order=ids[0];paired.append((float(Y[ranked]),float(Y[order]),int(ranked!=order),int(any(Y[ids]>=1))))
            stats[str(seed)]=dict(validation_pairwise=accuracy,contexts=len(paired),
                mean_policy_choice_utility=float(np.mean([p[0] for p in paired])),
                mean_chronological_choice_utility=float(np.mean([p[1] for p in paired])),
                distinct_choices=sum(p[2] for p in paired),contexts_with_positive=sum(p[3] for p in paired),
                top_positive=sum(p[0]>=1 for p in paired),first_positive=sum(p[1]>=1 for p in paired))
            if name=="whole":assert abs(accuracy-ver["seeds"][str(seed)])<1.e-7
        all_stats[name]=stats
    excluded=set(read(here/"guidance/blocked-rows.json"))
    assert all(not (set(v)&excluded) for v in inventory.values())
    return dict(training_rows=int(sum(~dev)),dev_rows=int(sum(dev)),blocked_rows={str(version): count for version, count in removed.items()},seeds=[13,37,73],
                limits="Counterfactual feature masking and refitting on historical data, not a held-v13 success rate. Groups share a prompt and pre-action reply vector; chronology is the original archive order.",
                ablations=all_stats)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--historical",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--check",action="store_true");a=p.parse_args()
    result=run(a.historical)
    if a.check:assert result==read(a.out)
    else:write(a.out,result)
    for k,v in result["ablations"].items():print(k,[round(w["validation_pairwise"],4) for w in v.values()])
