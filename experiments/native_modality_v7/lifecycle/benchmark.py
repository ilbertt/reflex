"""Run or replay the preregistered real-worker comparison."""
import argparse
import gzip
import json
from pathlib import Path
import platform

from .device import LifecycleDevice
from .policies import Conventional, Legacy

from .trials import METHODS, SEEDS, aggregate, run

def read(path):
    return json.loads(path.read_text())

def save(path, data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")

def raw_save(path, data):
    path.write_bytes(gzip.compress(json.dumps(data,separators=(",",":"),sort_keys=True,allow_nan=False).encode(),mtime=0))

def raw_read(path):
    return json.loads(gzip.decompress(path.read_bytes()))

def audit_decisions(raw, legacy=None):
    """Independently replay installed graphs and compare every chosen worker with its candidate set."""
    method=raw["method"]
    jobs={j["id"]:j for j in raw["jobs"]}
    controller=(LifecycleDevice() if method=="generated" else
                Legacy(legacy) if method.startswith("v6") and legacy else
                None if method.startswith("v6") else Conventional(method))
    candidates={}
    for t in raw["trace"]:
        action=t["action"]
        if action=="install":
            new,replies=controller.transaction(t["packets"])
            assert [list(r) for r in replies]==[list(r) for r in t["replies"]]
            assert (new is not None)==t["ok"]
            if new is not None:
                controller=new
        elif action=="event":
            candidates={}
        elif action=="decision":
            if isinstance(controller,Conventional):
                controller.revision=t["generation"]
            if controller is not None:
                assert tuple(t["outcome"])==controller.decide(t["fields"])
            candidates[t["id"]]=t["outcome"]
        elif action=="wake_worker":
            eligible=[(o[1],-jobs[j]["submitted"],-j,j) for j,o in candidates.items() if o[0]]
            assert eligible and max(eligible)[-1]==t["id"]
            candidates={}

def verify(rows, legacy=None):
    assert [(r["seed"],r["method"]) for r in rows] == [(s,m) for i,s in enumerate(SEEDS)
            for m in METHODS[i:]+METHODS[:i]]
    for s in SEEDS:
        paired=[[{k:j[k] for k in ("id","kind","program","input_sha256","expected_sha256","deadline_ms")}
                 for j in r["jobs"]] for r in rows if r["seed"]==s]
        assert all(g==paired[0] for g in paired)
    for r in rows:
        audit_decisions(r,legacy)
        jobs=r["jobs"]
        trace=r["trace"]
        assert len(jobs)==12 and len({j["id"] for j in jobs})==12
        assert all(j["correct"]==(j["state"]=="done" and j["output_sha256"]==j["expected_sha256"]) for j in jobs)
        assert all(t["uid"]>0 and t["sandbox"] for t in trace if t["action"]=="receipt" and t["state"]==3)
        assert all(t["before"]==t["after"] for t in trace if t["action"]=="install")
        assert all(t["observed_ns"]>=t["requested_ns"] for t in trace if t["action"]=="expiry")
        if r["method"]=="generated":
            assert len([t for t in trace if t["action"]=="install"])==2 and not r["inference"]
    return aggregate(rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policies",type=Path)
    parser.add_argument("--legacy",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    raw=args.output/"trials.json.gz"
    metrics=args.output/"summary.json"
    if args.replay:
        report=read(metrics)
        assert verify(raw_read(raw),read(args.legacy) if args.legacy else None)==report["methods"]
        print("Verified 35 paired trials, workload identity, worker receipts, timers and policy state.")
        return
    if not args.policies or not args.legacy:
        parser.error("--policies and --legacy are required for new measurement")
    policies,legacy=read(args.policies),read(args.legacy)
    rows=[]
    for i,seed in enumerate(SEEDS):
        for method in METHODS[i:]+METHODS[:i]:
            row=run(policies,method,seed,legacy=legacy)
            rows.append(row)
            print(seed, method, sum(j["correct"] for j in row["jobs"]),"/",len(row["jobs"]),flush=True)
    methods=verify(rows,legacy)
    raw_save(raw,rows)
    save(metrics,dict(host=platform.platform(),seeds=SEEDS,methods=methods,
                      source="replayed validation-selected numeric streams; routine inference count zero",
                      initial_prompt=policies["initial_prompt"],revision_prompt=policies["revision_prompt"]))
    print(metrics)

if __name__=="__main__":
    main()
