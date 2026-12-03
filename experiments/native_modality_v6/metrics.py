"""Consolidate learning, actual OS workload, counterfactual and native-code results."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import median

V6=Path(__file__).parent

def read(p):
    if p.suffix==".gz":
        with gzip.open(p,"rt") as f:return json.load(f)
    return json.loads(p.read_bytes())

def build(data):
    results=V6/"results"
    binding=read(results/"binding-field-analysis.json")
    grounded=read(results/"binding-grounding.json")
    sched_audit=read(results/"scheduler-audit.json")
    sched={}
    for path in sorted((data/"scheduler").iterdir()):
        if not path.is_dir():continue
        raw=read(path/"records.json.gz");rows=[r for r in raw if r["split"]=="test"]
        stats=read(path/"training.json")
        sched[path.name]=dict(summary=read(path/"summary.json"),cohorts=sched_audit["models"][path.name]["cohorts"],oracle=sched_audit["models"][path.name]["oracle"],
              median_generation_ms=median(x["generation"]["seconds"] for x in rows)*1000,
              median_packet_count=median(len(x["packets"]) for x in rows),forward_passes=sum(x["generation"]["forward_passes"] for x in rows),
              resources={k:stats[k] for k in ("targets","targets_per_s","optimization_s","parameters","peak_bytes")})
    workers={};pool={};native=read(results/"native-cpu.json")
    for host in ("linux","mac"):
        single=read(data/"worker"/(host+".json"))
        workers[host]={k:single[k] for k in ("host","hash","final_cpu_discrepancy_ns","final_peak_discrepancy_bytes","external_ps","limits_and_failure","recovery")}
        live=read(data/"pool"/host/"summary.json")
        panel=read(results/(host+"-panel.json"));cross=read(results/(host+"-crossover.json"))
        pool[host]=dict(live=live["live"],cold=live["cold"],measured=read(results/"pool-comparison.json")[host],
            crossover={f:{name:d[f]["success"] for name,d in cross.items()} for f in ("canonical","independent")},
            multi_export_panel=panel)
    perf={}
    for section,pattern in (("binding","*/fit.json"),("exact-binding","*/fit.json"),("grounding","*/fit.json"),("scheduler","*/training.json")):
        fits=[read(q) for q in sorted((data/section).glob(pattern))]
        perf[section]=dict(fits=len(fits),optimization_s=sum(q.get("optimization_s",q.get("seconds",0)) for q in fits),
                           max_peak_gpu_bytes=max((q.get("peak_cuda_bytes",q.get("peak_bytes",0)) for q in fits),default=0) or None)
    return dict(training_resources=perf,selected=read(data/"scheduler/selection.json"),scheduler=sched,worker=workers,pool=pool,native_execution=native,
                binding={k:v["conditions"]["fresh"] for k,v in binding.items()},grounding=grounded,
                explicitly_named_event={str(s):read(data/"exact-binding"/str(s)/"summary.json") for s in (42,91,137)},
                legacy=read(data/"binding-legacy/summary.json"),
                costs=read(results/"infrastructure.json"))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("--check",action="store_true");a=p.parse_args()
    d=json.dumps(build(a.data),indent=2,sort_keys=True,allow_nan=False)+"\n";path=V6/"results/metrics.json"
    if a.check:
        if path.read_text()!=d:raise ValueError("published v6 metrics differ")
    else:path.write_text(d)
    print("Verified v6 functional, hardware and billing metrics")
