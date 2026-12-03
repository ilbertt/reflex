"""Recompute the actual pool evidence using the original input bytes and recorded OS observations."""
import argparse
import gzip
import json
from pathlib import Path
import statistics

from . import suite
from .schedule_abi import PolicyDevice
from .pool_benchmark import action_audit,jobs,summarize_rows,sha
from .worker import SUCCEEDED,LIMITED


def install(rows,packets,dev=None):
    if dev is None:dev=PolicyDevice(rows)
    candidate=PolicyDevice.load(dev.dump())
    replies=[list(candidate.step(p)) for p in packets]
    valid=all(r[0]==0 for r in replies) and candidate.program.revision==dev.program.revision+1 and candidate.draft is None
    return (candidate if valid else dev),valid,replies


def inspect(group,case,packets):
    baseline=group["baseline"]
    events=suite.catalog(case)
    if baseline is None:
        dev,ok,replies=install(events,packets)
        assert group["first_install"]["ok"]==ok and group["first_install"]["receipts"]==replies
        assert suite.check(case,packets,events)==group["semantics"]
    else:dev=None
    jset={j.id:(j,w) for _,j,w in jobs(group["seed"])}
    assert len(jset)==len(group["jobs"])
    for row in group["jobs"]:
        job,expected=jset[row["id"]]
        assert row["input_sha256"]==sha(job.payload) and row["expected_sha256"]==sha(expected)
        assert row["input_bytes"]==len(job.payload) and row["deadline_ms"]==job.deadline_ms
        if row["status"]=="done":
            assert bytes.fromhex(row["output_hex"])==expected and row["output_sha256"]==sha(expected)
            assert row["attempts"][-1]["state"]==SUCCEEDED
            assert row["completion_ms"]>=row["wait_ms"]>=0
        assert all(t["cpu_ns"]>=0 and t["wall_ns"]>0 and t["peak_rss_bytes"]>=0 for t in row["attempts"])
        assert len(row["attempts"])<=2 and row["retries"]<=1
    assert group["counts"]==summarize_rows(group["jobs"],group["elapsed_s"])
    assert group["peak_simultaneous"]<=2 and group["expected_inputs_intact"]
    edit=group["edit"];cut=edit["round_cut"] if edit else len(group["rounds"])
    assert group["before_edit_actions"]==action_audit(group["rounds"][:cut],case.law)
    if edit:
        new=next(c for c in suite.cases("live") if c.cohort=="revision")
        assert group["after_edit_actions"]==action_audit(group["rounds"][cut:],new.law)
        assert group["old_policy_after_edit"]==action_audit(group["rounds"][cut:],case.law)
        assert edit["preserved"] and edit["before"]==edit["after"]
        revised,ok,replies=install(events,edit["packets"],dev)
        assert ok==edit["receipt"]["ok"] and replies==edit["receipt"]["receipts"]
        assert sha(revised.dump())==edit["published_image_sha256"]
    last_class=0;dispatch=[]
    for i,round_ in enumerate(group["rounds"]):
        engine=revised if edit and i>=cut else dev
        options=[]
        for jid,fields,eligible,rank in round_["candidates"]:
            assert fields[0]==jset[jid][0].kind and fields[3] in (0,1)
            assert fields[4]>=-1 and fields[5]>=-1 and fields[7] in (0,1) and fields[8]==round_["event"]
            if baseline=="manual":computed=suite.reference(case.law,fields)[:2]
            elif baseline=="fifo":computed=(True,0)
            elif baseline=="fixed_priority":computed=(True,int(fields[0]==1))
            elif baseline=="class_rr":computed=(True,-((fields[0]-last_class-1)%4))
            else:computed=engine.decide(fields)[:2]
            assert list(computed)==[eligible,rank],(i,jid)
            if eligible:options.append((rank,-jid,jid))
        selected=max(options)[2] if options else 0
        assert selected==round_["selected"]
        if selected:
            dispatch.append(selected)
            last_class=jset[selected][0].kind
    assert dispatch==[d["id"] for d in group["dispatches"]]
    if dev is not None:
        assert group["invalid_unchanged"] and not group["invalid_edit"]["ok"]
    if group["failures"] and dev is not None:
        for f in group["failures"]:
            if "fields" in f:assert dev.decide(f["fields"])[2]==f["retry"]
    return dict(jobs=len(jset),outputs=group["counts"]["correct_outputs"],dispatches=len(dispatch),checks=len(group["rounds"]),
                actual_cpu_ns=sum(t["cpu_ns"] for j in group["jobs"] for t in j["attempts"]))


def audit(folder):
    with gzip.open(folder/"records.json.gz","rt") as f:raw=json.load(f)
    compact=json.loads((folder/"summary.json").read_text())
    a,b,c,d=suite.cases("live")
    from dataclasses import replace
    canonical=replace(a,id="live.canonical.background",prompt=suite.wording(a.law))
    live={case.id:inspect(raw["live"][case.id],case,raw["live"][case.id]["packets"]) for case in (a,canonical,c,d,replace(c,id="live.canonical.unseen",prompt=suite.wording(c.law)),replace(d,id="live.canonical.recovery",prompt=suite.wording(d.law)))}
    totals={};counter={}
    for run in raw["comparisons"]:
        method=run["method"]
        case=canonical if method=="native_canonical" else a
        gen=raw["canonical_comparison_generation" if method=="native_canonical" else "comparison_generation"]
        check=inspect(run,case,gen["packets"])
        totals[method]={k:totals.get(method,{}).get(k,0)+v for k,v in check.items()}
        tape=[(j["id"],j["scheduled_ms"],j["input_sha256"],j["program"],j["deadline_ms"]) for j in run["jobs"]]
        assert counter.setdefault(run["trial"],tape)==tape
    for m,stats in raw["summary"].items():
        group=[q["counts"] for q in raw["comparisons"] if q["method"]==m]
        assert len(group)==raw["trials"] and totals[m]["jobs"]==stats["total_jobs"]
        for k,v in stats["median_of_trial_metrics"].items():
            values=[q[k] for q in group if q[k] is not None]
            assert v==(statistics.median(values) if values else None)
    assert compact["summary"]==raw["summary"]
    if raw["cold"]["success"]:
        assert not raw["cold"]["neural_modules"] and raw["cold"]["status"]==["done","done"]
    return dict(live=live,comparison=totals,methods=len(totals),trials_per_method=raw["trials"],
                cold=raw["cold"]["success"],verified=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path);p.add_argument("--out",type=Path)
    a=p.parse_args();d=audit(a.folder);s=json.dumps(d,sort_keys=True,indent=2)
    if a.out:a.out.write_text(s+"\n")
    print(s)
