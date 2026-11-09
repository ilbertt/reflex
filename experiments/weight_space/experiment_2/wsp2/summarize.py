"""Aggregate Experiment 2 measurements and reproduce plots."""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def read(p): return json.loads(Path(p).read_text())
def ms(v): return {"mean": float(statistics.mean(v)), "std": float(statistics.stdev(v)) if len(v)>1 else 0.0, "values": v}


def collect(root, condition, limit=0):
    suffix = f"_n{limit}" if limit else ""; runs = []
    for seed in (0,1,2):
        runs.append({"seed": seed, "evaluation": read(root/f"{condition}{suffix}_seed{seed}.json"),
                     "training": read(root/f"train_{condition}{suffix}_seed{seed}.json"),
                     "history": read(root/f"history_{condition}{suffix}_seed{seed}.json")})
    summary = {}
    for split in ("test","ood"):
        summary[f"{split}_word_accuracy"] = ms([r["evaluation"]["splits"][split]["teacher_forced_word_accuracy"] for r in runs])
        for metric in ("task_success","protocol_correctness","recovery_success","heldout_pair_success","mean_steps"):
            summary[f"{split}_{metric}"] = ms([r["evaluation"]["splits"][split]["closed_loop"][metric] for r in runs])
    summary["training_seconds"] = ms([r["training"]["runtime_seconds"] for r in runs])
    summary["peak_rss_mb"] = ms([r["training"]["peak_rss_mb"] for r in runs])
    return {"runs":runs,"summary":summary,"train_scenarios":limit or 512}


def savefig(fig,path): fig.tight_layout();fig.savefig(path,dpi=180);plt.close(fig)


def make_plots(root, full, low, immediate, programmed):
    fig,ax=plt.subplots(figsize=(7,4.3))
    for c in ("baseline","hybrid"):
        ys=[]
        for r in full[c]["runs"]:
            h=r["history"];x=[z["examples_consumed"] for z in h];ys.append([z["val_word_accuracy"] for z in h])
        y=np.asarray(ys);ax.plot(x,y.mean(0),label=c);ax.fill_between(x,y.min(0),y.max(0),alpha=.18)
    ax.set(xlabel="Training steps consumed",ylabel="Validation exact instruction accuracy",ylim=(0,1.03));ax.grid(alpha=.2);ax.legend()
    savefig(fig,root/"learning_curves.png")
    fig,ax=plt.subplots(figsize=(7,4.3));labels=[];means=[];errs=[]
    for n in (32,128,512):
        for c in ("baseline","hybrid"):
            d=full[c] if n==512 else low[n][c];labels.append(f"{c}\n{n}");m=d["summary"]["ood_task_success"];means.append(m["mean"]);errs.append(m["std"])
    ax.bar(range(len(labels)),means,yerr=errs,capsize=3);ax.set_xticks(range(len(labels)),labels)
    ax.axhline(1.0,color="green",linestyle="--",label="programmed / deterministic")
    ax.set(ylabel="OOD end-to-end success",ylim=(0,1.08));ax.grid(axis="y",alpha=.2);ax.legend()
    savefig(fig,root/"data_efficiency.png")
    fig,ax=plt.subplots(figsize=(7,4.3));x=np.arange(2)
    for i,kind in enumerate(("bitwise","hierarchical","field")):
        runs=[r for r in immediate["runs"] if r["kind"]==kind]
        vals=[[r[s]["execution_success"] for s in ("val","ood")] for r in runs]
        ax.bar(x+(i-1)*.25,np.mean(vals,axis=0),.25,yerr=np.std(vals,axis=0),label=kind,capsize=3)
    ax.set_xticks(x,["unseen validation","OOD"]);ax.set(ylabel="Executed instruction semantic success",ylim=(0,1.08));ax.legend();ax.grid(axis="y",alpha=.2)
    savefig(fig,root/"immediate_decoders.png")


def main():
    p=argparse.ArgumentParser();p.add_argument("--root",default="experiments/weight_space/experiment_2");a=p.parse_args();exp=Path(a.root);root=exp/"results"
    full={c:collect(root,c) for c in ("baseline","hybrid")};low={n:{c:collect(root,c,n) for c in ("baseline","hybrid")} for n in (32,128)}
    immediate=read(root/"immediate.json");programmed=read(root/"programmed.json")
    metrics={"format":2,"git_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        "hardware":{"chip":subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
        "memory_bytes":int(subprocess.check_output(["sysctl","-n","hw.memsize"],text=True)),"platform":platform.platform(),
        "python":sys.version.split()[0],"torch":torch.__version__,"device":"mps"},
        "dataset":read(root/"data/manifest.json"),"architecture":{"observation_dim":60,"event_units":16,"recurrent_units":128,
        "structured_outputs":"opcode + 3 register fields + 12 signed immediate bits","parameters":programmed["parameters"]},
        "programmed":programmed,"baseline":full["baseline"],"hybrid":full["hybrid"],"low_data":{str(n):v for n,v in low.items()},
        "random_untrained":read(root/"random_untrained.json"),"deterministic":read(root/"deterministic.json"),"immediate":immediate,
        "experiment_1_comparison":read("experiments/weight_space/results/metrics.json")}
    (root/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n");make_plots(root,full,low,immediate,programmed)
    print(json.dumps({"baseline_ood":full["baseline"]["summary"]["ood_task_success"],"hybrid_ood":full["hybrid"]["summary"]["ood_task_success"],
                      "programmed_ood":programmed["splits"]["ood"]["closed_loop"]["task_success"]},indent=2))


if __name__=="__main__":main()
