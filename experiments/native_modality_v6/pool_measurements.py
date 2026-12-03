"""Recalculate paired rank, latency and resource summaries from OS-worker trial receipts."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import median

from .pool_audit import audit
from .pool_benchmark import quantile
from .worker import LIMITED


def measure(folder):
    verified=audit(folder)
    with gzip.open(folder/"records.json.gz","rt") as f:raw=json.load(f)
    table={};by_trial={}
    for method in sorted(verified["comparison"]):
        runs=sorted((r for r in raw["comparisons"] if r["method"]==method),key=lambda r:r["trial"])
        by_trial[method]={r["trial"]:r for r in runs}
        all_jobs=[j for r in runs for j in r["jobs"]]
        samples=[t for j in all_jobs for t in j["attempts"]]
        committed=[j for j in all_jobs if j["status"]=="done"]
        lat=[j["completion_ms"] for j in committed]
        first_queue=[j["wait_ms"] for j in committed]
        interactive=[j for j in all_jobs if j["class"]==1]
        lags=[j["actual_arrival_ms"]-j["scheduled_ms"] for j in all_jobs]
        deadlines=sum(j["status"]=="done" and j["completion_ms"]<=j["deadline_ms"] for j in all_jobs)
        interactive_met=sum(j["status"]=="done" and j["completion_ms"]<=j["deadline_ms"] for j in interactive)
        table[method]=dict(offered=len(all_jobs),completed=len(committed),all_bytes_verified=sum(j["verified"] for j in all_jobs),
             correct_deadlines=deadlines,interactive_deadlines_met=interactive_met,interactive_deadlines=len(interactive),
             aggregate_worker_cpu_ms=sum(a["cpu_ns"] for a in samples)/1e6,
             peak_worker_resident_bytes=max((a["peak_rss_bytes"] for a in samples),default=0),
             maximum_sampled_pool_rss=max(r["peak_sampled_pool_rss"] for r in runs),
             maximum_concurrency=max(r["peak_simultaneous"] for r in runs),worker_limit_events=sum(a["state"]==LIMITED for a in samples),
             pending_wait_median_ms=median(first_queue) if first_queue else None,pooled_all_job_p95_ms=quantile(lat,.95),
             eligible_interactive_p95_ms=quantile([j["completion_ms"] for j in interactive if j["status"]=="done"],.95),
             median_trial_interactive_p95_ms=raw["summary"][method]["median_of_trial_metrics"]["interactive_p95_ms"],
             median_trial_background_throughput=raw["summary"][method]["median_of_trial_metrics"]["background_jobs_per_s"],
             median_arrival_lag_ms=median(lags),max_arrival_lag_ms=max(lags),
             observed_events=sum(len(r["events"]) for r in runs),
             unknown_active_measurement_holds=sum(len(r.get("unavailable_measurements",[])) for r in runs),
             initial_queue_admissions=sum(len(r["dispatches"]) for r in runs))
    pairs={}
    for m in table:
        if m=="native":continue
        diffs=[]
        for i,r in by_trial[m].items():
            a=by_trial["native"][i]["counts"]["interactive_p95_ms"]
            b=r["counts"]["interactive_p95_ms"]
            if a is not None and b is not None:diffs.append(a-b)
        pairs[m]=dict(valid_pairs=len(diffs),differences_ms=diffs,median_difference_ms=median(diffs) if diffs else None,
                      minimum_ms=min(diffs) if diffs else None,maximum_ms=max(diffs) if diffs else None,
                      lower_native_latency=sum(d<0 for d in diffs))
    return dict(host=raw["platform"],os_observation=raw.get("host_observation"),reference_records_replayed=verified["verified"],
                paired_trials=raw["trials"],time_definition="job latency starts at actual submission; first queue wait ends at first dispatch",
                arms=table,native_minus_comparator_interactive_p95=pairs)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    d={k:measure(a.data/k) for k in ("mac","linux")}
    a.out.write_text(json.dumps(d,sort_keys=True,indent=2)+"\n")
    for host,x in d.items():print(host,x["os_observation"],x["arms"]["native"],flush=True)
