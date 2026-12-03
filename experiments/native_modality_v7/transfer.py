"""Verbatim transfer requests and a controlled, externally labelled feedback diagnostic."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

from .learning import corpus
from .learning.model import Emitter
from .learning.study import probes, reference, score, totals, write, zip_json
from .lifecycle.device import LifecycleDevice


def transfer():
    text = Path(__file__).with_name("TRANSFER.md").read_text()
    prompts = re.findall(r"^\d+\. (.+)$",text,re.M)
    laws = [(1,10,0,20,80,4),(2,10,0,10,40,4),(1,5,19,23,71,7),(3,6,7,37,5000,5)]
    assert len(prompts) == 8
    return [dict(id=f"verbatim.{i+1}",prompt=p,cohort="verbatim",
                 law=vars(corpus.Law(*laws[i//2])),revision=int(i//2==1)) for i,p in enumerate(prompts)]


def fields(row_id):
    rng = random.Random(int.from_bytes(hashlib.sha256(row_id.encode()).digest()[:8],"big"))
    kinds = rng.sample([1,2,3,4],4)
    events = rng.sample([1,2,3,rng.choice([4,5,7])],4)
    return [(kind,1,2,1,rng.choice([0,5,12,24]),rng.choice([0,5,12,24]),
             rng.choice([0,5,11,21,35,49,73,125]),0,event,rng.randrange(2),1)
            for kind,event in zip(kinds,events)]


def feedback(rows, models):
    details = []
    summary = {}
    for case in rows:
        law = corpus.Law(**case["law"])
        obs = fields(case["id"])
        target = [reference(law,f) for f in obs]
        checked = set(probes(law))
        overlap = sum(f in checked for f in obs)
        original = LifecycleDevice()
        if case["revision"]:
            original,_ = original.transaction(corpus.teacher(corpus.INITIAL,0))
        choices = {}
        for label,model in models.items():
            packets,_ = model(case["prompt"],case["revision"])
            result = score(case,packets)
            program,_ = original.transaction(packets)
            choices[label]=dict(packets=packets,score=result,
                                observed=[(program or original).decide(f) for f in obs])
        candidates = [m for m in choices if not m.startswith("assembly")]
        pool = [m for m in candidates if choices[m]["score"]["valid"]] or candidates
        selections = {}
        for name, count, signals in (("none",0,target),("one",1,target),("two",2,target),("four",4,target),
                                      ("rotated",4,target[1:]+target[:1])):
            def hits(m):
                return sum(a==b for pred,answer in zip(choices[m]["observed"][:count],signals[:count])
                           for a,b in zip(pred,answer))
            selections[name]=max(pool,key=hits)
        details.append(dict(id=case["id"],cohort=case["cohort"],prompt=case["prompt"],law=case["law"],
                            observations=obs,feedback=target,overlap=overlap,choices=choices,selected=selections))
    for group in ("primary","verbatim"):
        panel=[r for r in details if (r["cohort"]=="verbatim")==(group=="verbatim")]
        counts=Counter()
        for r in panel:
            for name,m in r["selected"].items():
                counts[name]+=r["choices"][m]["score"]["exact"]
            counts["candidate_ceiling"]+=any(v["score"]["exact"] for k,v in r["choices"].items() if not k.startswith("assembly"))
            counts["overlapping_feedback_probes"]+=r["overlap"]
        summary[group]=dict(n=len(panel),**counts)
        if group=="verbatim":
            summary["verbatim_by_fit"]={m:totals([r["choices"][m] for r in panel]) for m in models}
    return details,summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--summary",type=Path,required=True)
    a=p.parse_args()
    models={f"{kind}-{seed}":Emitter(a.models/f"{kind}-{seed}") for kind in ("typed","native","assembly") for seed in corpus.SEEDS}
    rows,summary=feedback(corpus.rows("test")+transfer(),models)
    zip_json(a.out,rows)
    write(a.summary,summary)
