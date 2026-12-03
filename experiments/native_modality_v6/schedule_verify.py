"""Independent score-program interventions, whole tensor/packet replay and corpus audit."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import torch
from . import scheduler as model,suite
from .schedule_abi import A

def check_corpus(out):
    examples=[];stats={}
    for split,cases in (("expanded_train",model.support()),("validation",suite.cases("validation")),("test",suite.cases("test")),("live",suite.cases("live"))):
        hashes=[];prompts=set()
        for c in cases:
            cat=suite.catalog(c);p=suite.teacher(c,cat);s=suite.check(c,p)
            assert s["success"] and s["checks"]==504
            item=dict(split=split,id=c.id,cohort=c.cohort,prompt=c.prompt,seed=c.seed,catalog=cat,revision=c.revision,packets=p,receipts=s["receipts"],truth_checks=s["checks"])
            examples.append(item);hashes.append(hashlib.sha256(json.dumps(item,sort_keys=True).encode()).hexdigest());prompts.add(c.prompt)
        stats[split]=dict(n=len(cases),unique_prompts=len(prompts),verified_decisions=sum(x["truth_checks"] for x in examples if x["split"]==split),
                          digest=hashlib.sha256("".join(hashes).encode()).hexdigest())
    support_laws={c.law for c in model.support()};support_prompts={c.prompt for c in model.support()}
    for c in suite.cases("test"):
        if c.cohort in ("unseen_combination","event_pair","threshold","new_class"):assert c.law not in support_laws
        if c.cohort in ("independent","literal","unseen_combination"):assert c.prompt not in support_prompts
    if out:
        with out.open("wb") as stream,gzip.GzipFile(filename="",fileobj=stream,mode="wb",mtime=0) as f:
            f.write(json.dumps(examples,separators=(",",":"),sort_keys=True).encode())
    return stats

def audit(root):
    results={}
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():continue
        with gzip.open(folder/"records.json.gz","rt") as f:rows=json.load(f)
        checked=Counter();cohorts={};oracle=Counter()
        for split in ("validation","test","live"):
            sampled=[r for r in rows if r["split"]==split]
            for c,r in zip(suite.cases(split),sampled,strict=True):
                assert (c.id,c.prompt)==(r["id"],r["prompt"])
                assert [list(x) for x in suite.catalog(c)]==r["catalog"]
                score=suite.check(c,r["packets"])
                assert score==r["score"]
                checked[split]+=1
                if split!="test":continue
                pair=cohorts.setdefault(c.cohort,[0,0]);pair[0]+=score["success"];pair[1]+=1
                g=suite.teacher(c);p=r["packets"]
                def insert(body,bindings):
                    return [q for q in body if q and q[0] not in (A.BIND,A.COMMIT)]+[b for b in bindings if b and b[0]==A.BIND]+[[int(A.COMMIT)]]
                for label,test in (("actual",p),("rewrapped",insert(p,p)),("event_only",insert(p,g)),("body_only",insert(g,p)),("both",g)):
                    oracle[label]+=suite.check(c,test)["success"]
        results[folder.name]=dict(replayed=dict(checked),cohorts=cohorts,oracle=dict(oracle))
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--models",type=Path,required=True);p.add_argument("--corpus",type=Path)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    result=dict(corpus=check_corpus(a.corpus),models=audit(a.models));a.out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
