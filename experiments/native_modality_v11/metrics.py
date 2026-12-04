"""Recompute the aggregate release receipt from the per-request research records."""
import argparse
from collections import Counter
import statistics
from pathlib import Path
from .study.experiment import read,write
from .bench.panel import cases
from .study.oracle import candidate_answer
from .replay import challenge
from .assets import IMAGES

def metrics(root):
    study=root/"study"; machine=root/"machine"
    records=read(study/"comparisons.json.gz")
    byid={r["id"]:r for r in records}
    goals=cases();assert len(records)==len(goals)==len(byid)
    primary=read(study/"guest-summary.json");summary=read(study/"summary.json")
    variants=Counter();trials=Counter();ticks=[];changed=[];authors={}
    for c in goals:
        key=c["id"];name=key+".json.gz"
        a=read(root/"challenge"/name);b=read(root/"review"/name)
        assert challenge(a)==challenge(b) and a["questions"]<=3,key
        original=byid[key]["arms"]["information_with_revision"]
        variants["requests"]+=1;variants["correct_outcomes"]+=b["exact"];variants["commits"]+=b["committed"]
        variants["correct_installs"]+=b["exact"] and b["committed"];variants["questions"]+=b["questions"]
        variants["extra_questions"]+=b["extra"] is not None
        variants["unresolved"]+=not b["exact"] and not b["committed"]
        if (b["committed"],b["exact"])!=(original["committed"],original["exact"]):changed.append(key)
        author=authors.setdefault(c["author"],Counter())
        author["requests"]+=1;author["primary_correct"]+=original["exact"];author["review_correct"]+=b["exact"]
        trace=read(root/"trials"/name);assert trace["state_preserved_before_commit"]
        assert trace["candidates"]==read(study/"guest"/name)["transaction"]["candidates"],key
        trials["candidates"]+=len(trace["candidates"]);seen=set()
        for i,x,y,acc,last,kind,nxt,status,value,failed,time in trace["trials"]:
            assert not failed and time>=0
            assert candidate_answer(trace["candidates"][str(i)]["rows"],(x,y,acc,last,kind,nxt),c["prior_slot0"])==(status,value)
            seen.add(i);ticks.append(time)
            trials["sequence_probes"]+=kind!=0;trials["checked_overflows"]+=status==6
        trials["candidates_invoked"]+=len(seen)
    trials["observations"]=len(ticks);trials["median_ticks"]=statistics.median(ticks)
    variants["wrong_installs"]=variants["commits"]-variants["correct_installs"]
    variants["abstentions"]=variants["requests"]-variants["commits"]
    variants["commit_precision"]=variants["correct_installs"]/variants["commits"]
    compact=read(root/"gen/candidate-audit.json");diagnostics=read(study/"diagnostics.json")
    lat=read(machine/"latency.json")
    sealed={k:read(machine/(k+".json")) for k in ("sealed-direct","sealed-firmware","sealed-review","sealed-structural")}
    assert all(v["completed"] for v in sealed.values())
    assert sealed["sealed-direct"]["image_sha256"]==IMAGES["reflex-v11.elf"]
    checks=read(machine/"fixture.json")["checks"];assert all(checks.values())
    return dict(base="becfd6c4a47cf25a58700e7a478788c50eae1ddd",runtime="x86-64 QEMU TCG on Apple M3 Pro",
        cost=dict(runpod_usd=0,new_training_runs=0,pods=0,network_volumes=0,global_volumes=0,physical_hardware=False),
        source_models="Pinned v10 readouts and Qwen2.5-0.5B-Instruct. No new adapters.",
        historical=read(root/"gen/v10-diagnosis.json"),audited_parent_sources=compact["checked_proposals"],
        linked_diagnosis=compact["fixed_correct_callee_link_controls"],comparisons=summary,
        primary_guest=primary,structural_splits=read(study/"structural-summary.json")["information_with_revision"],
        review=dict(variants),changed_dispositions=changed,wording=authors,protected_candidate_calls=dict(trials),
        pair_equivalence=diagnostics["diversity"],cache_control=diagnostics["cache"],
        confirmation_search=diagnostics["question_cost"]["information_with_revision"],
        historical_search={k:v for k,v in read(root/"gen/search-ablation.json")["methods"].items() if k.endswith("_32")},
        qemu_snapshot_recovery=read(study/"checkpoint.json.gz")["semantic"],
        machine=dict(assets=IMAGES,guest_footprint=read(machine/"layouts.json")["direct"],
                     protocol_checks=len(checks),base_workspace_checks=236,numerical_path=read(machine/"numerical-path.json"),
                     runtime_us=lat["guest_exec_us"],stable_qwen_calls=lat["qwen_forwards_during_stable_execution"],
                     serial_roundtrip_us=lat["host_transaction_us"],
                     boots={k:dict(steps=v["steps"],boot_ms=v["boot_ns"]/1e6) for k,v in sealed.items()},
                     ram=[{k:v[k] for k in ("mode","ram_mib","verified")} for v in read(machine/"ram.json")]))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--check",action="store_true")
    a=p.parse_args();result=metrics(a.data)
    if a.check:assert result==read(a.out),"aggregate changed"
    else:write(a.out,result)
    print("Verified aggregate from complete held trajectories.",result["review"])
