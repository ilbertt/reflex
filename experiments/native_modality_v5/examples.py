"""Reconstruct selected successful and unsuccessful policies on actual unseen event tapes."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from . import suite
from .suite_oracle import external,verify

def load(path):
    with gzip.open(path,"rt") as f:return json.load(f)

def sample(data):
    # These examples were selected after scoring. Cohort aggregates include every attempt.
    run=load(data/"graph/factored_inline-137/records.json.gz")
    c=next(c for c in suite.cases("test") if c.key=="test.cross_capability.005")
    g=next(r["generation"] for r in run["rows"] if r["case"]==c.key)
    w=suite.setup(c)
    assert [list(w.step(p)) for p in g["packets"]]==g["receipts"]
    score=verify(c,w);assert score["success"]
    init,tape=suite.scenario(c)
    trace=[];picture=None
    for event,update in tape:
        external(w,update);rc=w.deliver(event);state=w.snapshot()
        trace.append(dict(event=list(event),receipt=list(rc),pending=sum(j["state"]==0 for j in state["jobs"]),
                          completed=sum(j["state"]==1 for j in state["jobs"])))
        for f in state["files"]:
            if f["derived"] and picture is None:
                source=next(s for s in state["files"] if s["id"]==f["source"])
                expected=b"".join(source["data"][y*source["width"]:(y+1)*source["width"]:c.spec.stride] for y in range(0,source["height"],c.spec.stride))
                assert expected==f["data"]
                picture=dict(source=source["name"],derived=f["name"],parent=f["parent"],
                             source_size=[source["width"],source["height"]],derived_size=[f["width"],f["height"]],
                             source_sha256=hashlib.sha256(source["data"]).hexdigest(),output_sha256=hashlib.sha256(f["data"]).hexdigest())
    lives=[]
    for arm,idx in (("direct-42",0),("direct-137",1),("direct-42",2),("typed-42",3)):
        raw=load(data/"models"/arm/"records.json.gz");d=raw["demos"][idx]
        lives.append(dict(arm=arm,**{k:d[k] for k in ("case","requests","initial","changed","success","old_policy_incorrect_events",
                   "pending_at_change","preserved_jobs","rollback","invalid_receipts","model_free_workers","worker_neural_modules")},
                   phases=[dict(correct=sum(r["correct"] for r in phase),events=len(phase),
                                dispatched=sum(len(r["receipt"])==7 and r["receipt"][2]!=0 for r in phase)) for phase in d["phases"]]))
    return dict(selection="illustrations selected after scoring; complete denominators in metrics",live=lives,
                cross=dict(model="factored_inline-137",case=c.key,prompt=c.prompt,packets=g["packets"],handler_map=w.snapshot()["handlers"],
                           image=picture,tape=trace,correct_events=score["correct_events"],offered=score["offered"]))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.write_text(json.dumps(sample(a.data),indent=2,sort_keys=True)+"\n")
