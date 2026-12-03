"""Recompute compact v5 measurements from signed-off export, device and verifier records."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import median

V5=Path(__file__).resolve().parent

def read(p):
    if p.suffix==".gz":
        with gzip.open(p,"rt") as f:return json.load(f)
    return json.loads(p.read_bytes())

def demos(rows):
    return [dict(case=d["case"],initial=d["initial"],changed=d["changed"],pending=d["pending_at_change"],
                 jobs_preserved=d["preserved_jobs"],invalid_rejected=d["rollback"],success=d["success"]) for d in rows]

def compile_results(data):
    r=V5/"results"
    receipt=read(r/"policy-replay.json")
    neural=read(r/"policy-neural.json");literal=read(r/"literal.json")
    stress=read(r/"stress.json");probes=read(r/"cross-boundary.json");surgery=read(r/"body-registration.json")
    models={};graph={}
    for p in sorted((data/"models").iterdir()):
        raw=read(p/"records.json.gz");stats=read(p/"training.json")
        panels=read(p/"summary.json");primary=panels["test/primary"]
        counts=Counter(x["cohort"] for x in raw["panels"]["test/primary"] if x["execution"]["success"])
        assert sum(counts.values())==primary["success"]
        timing=[x["generation"]["seconds"] for x in raw["panels"]["test/primary"]]
        models[p.name]=dict(test=primary,validation=panels["validation/primary"]["success"],
             cohorts={k:[a["success"],a["n"]] for k,a in receipt[p.name]["cohorts"].items()},
             attempts=len(timing),median_request_to_policy_ms=round(median(timing)*1000,3),
             train={k:stats[k] for k in ("targets","seconds","targets_per_second","peak_allocated_bytes","parameters","steps")},
             learned_helpers=receipt[p.name]["helpers"],comparisons={k:v["success"] for k,v in panels.items()},
             common_recurrent_budget=receipt[p.name]["common_pass_budget"],demos=demos(raw["demos"]),
             stress=stress["runs"][p.name]["overall"],literal_successes=literal[p.name]["passed"],
             boundary_passed=probes["models"][p.name]["passed"],cross_stage_oracles=surgery[p.name]["cross_capability"])
    for p in sorted((data/"graph").iterdir()):
        raw=read(p/"records.json.gz");fit=read(p/"fit.json")
        tests=[row for row in raw["rows"] if row["split"]=="test"]
        counts=Counter(x["cohort"] for x in tests if x["success"])
        graph[p.name]=dict(passed=sum(counts.values()),n=len(tests),cohorts=dict(counts),
                strict_cross_capability=probes["models"][p.name]["passed"],demos=demos(raw["demos"]),
                median_build_ms=round(1000*median(x["generation"]["seconds"] for x in tests),3),
                forward_passes=sum(x["generation"]["passes"] for x in tests),
                packets=sum(len(x["generation"]["packets"]) for x in tests),
                training={k:fit[k] for k in ("targets","optimization_s","targets_per_s","peak_bytes","trainable")})
    profile={}
    for arm in sorted({x["model"] for x in read(data/"profile.json")}):
        rows=[x for x in read(data/"profile.json") if x["model"]==arm]
        profile[arm]={k:round(median(x[k] for x in rows),3) for k in ("total_ms","cuda_model_intervals_ms","device_dispatch_ms")}
    sg=read(r/"subgraph.json")
    harvested={s:dict(admitted=v["auxiliary"]["admitted"],unique=v["auxiliary"]["distinct_objects"],
                      arms={k:info["score"]["by_cohort"] for k,info in v["auxiliary"]["arms"].items()}) for s,v in sg.items()}
    return dict(models=models,graph=graph,retrieved_subgraphs=harvested,profile_medians=profile,v4_diagnosis=read(r/"v4-diagnostics.json"),
        relational=read(data/"relational/summary.json"),ablation=read(data/"input-ablation/summary.json"),
        paired_live=read(r/"paired-live.json"),reference=read(V5/"suite-receipt.json")["test"],
        verified=dict(panel_attempts=sum(x["trials"] for x in receipt.values()),dispatched_packets=sum(x["packets"] for x in receipt.values()),
                      autonomous_handler_invocations=sum(x["executions"] for x in receipt.values()),model_live_trials=sum(x["demos"] for x in receipt.values()),
                      regenerated_primary=sum(x["primary"] for x in neural.values()),regenerated_helpers=sum(x["helper_count"] for x in neural.values()),
                      differing_actions=sum(len(x["different_actions"]) for x in neural.values()),
                      differing_outcomes=sum(len(x["different_functional_records"]) for x in neural.values())),
        infrastructure=read(r/"infrastructure.json"))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("--check",action="store_true");a=p.parse_args()
    result=json.dumps(compile_results(a.data),indent=2,sort_keys=True,allow_nan=False)+"\n"
    dest=V5/"results/metrics.json"
    if a.check:
        if result!=dest.read_text():raise ValueError("v5 aggregates differ")
    else:dest.write_text(result)
    print("Verified v5 aggregate measurements")
