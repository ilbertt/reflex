"""Aggregate retention/acquisition metrics and reproduce Experiment 3 plots."""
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


def read(p):return json.loads(Path(p).read_text())
def ms(v):return {"mean":float(statistics.mean(v)),"std":float(statistics.stdev(v)) if len(v)>1 else 0.0,"values":v}


def collect(root,name,limit=512):
    runs=[]
    for seed in (0,1,2):
        stem=f"{name}_n{limit}_seed{seed}";ckpt=Path("experiments/weight_space/experiment_3/checkpoints")/f"{stem}.pt"
        runs.append({"seed":seed,"evaluation":read(root/f"{stem}.json"),"training":read(ckpt.with_suffix(".train.json")),
                     "history":read(ckpt.with_suffix(".history.json"))})
    summary={}
    for metric in ("task_success","acquisition_success","recovery_success","copy_success","branch_write_success","long_horizon_success","mean_steps"):
        summary[f"new_ood_{metric}"]=ms([r["evaluation"]["new"]["ood"]["closed_loop"][metric] for r in runs])
    summary["retention_ood_task_success"]=ms([r["evaluation"]["retention"]["ood"]["closed_loop"]["task_success"] for r in runs])
    summary["new_test_acquisition_success"]=ms([r["evaluation"]["new"]["test"]["closed_loop"]["acquisition_success"] for r in runs])
    summary["retention_test_task_success"]=ms([r["evaluation"]["retention"]["test"]["closed_loop"]["task_success"] for r in runs])
    summary["new_ood_word_accuracy"]=ms([r["evaluation"]["new"]["ood"]["teacher_forced_word_accuracy"] for r in runs])
    summary["training_seconds"]=ms([r["training"]["runtime_seconds"] for r in runs])
    summary["peak_rss_mb"]=ms([r["training"]["peak_rss_mb"] for r in runs])
    return {"runs":runs,"summary":summary}


def main():
    p=argparse.ArgumentParser();p.add_argument("--root",default="experiments/weight_space/experiment_3");a=p.parse_args();exp=Path(a.root);root=exp/"results"
    names=("gru_ce","full_ce","output_only_ce","residual_ce","gated_ce","residual_combined","gated_combined","residual_dagger")
    conditions={n:collect(root,n) for n in names}
    low={n:{mode:collect(root,f"{mode}_combined",n) for mode in ("residual","gated")} for n in (64,256)}
    metrics={"format":3,"git_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        "hardware":{"chip":subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
        "memory_bytes":int(subprocess.check_output(["sysctl","-n","hw.memsize"],text=True)),"platform":platform.platform(),
        "python":sys.version.split()[0],"torch":torch.__version__,
        "evaluation_device":"cpu","training_devices":"MPS diagnostics/early grid; CPU remaining grid after memory pressure"},
        "diagnostics":read(root/"diagnostics.json"),"original":read(root/"original.json"),"gru_untrained":read(root/"gru_untrained.json"),
        "deterministic":read(root/"deterministic.json"),"conditions":conditions,"low_data":{str(n):v for n,v in low.items()},
        "gate_analysis":read(root/"gate_analysis.json"),
        "data":read(root/"data/manifest.json")}
    (root/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n")
    # Instrumented collapse diagnostics.
    diag=metrics["diagnostics"]["variants"]
    fig,axes=plt.subplots(1,2,figsize=(10,4.2))
    for name,v in diag.items():
        h=v["history"];x=[z["epoch"] for z in h]
        axes[0].plot(x,[z["probe_task_success"] for z in h],label=name)
        axes[1].plot(x,[z["weight_delta_l2"].get("transition",0) for z in h],label=name)
    axes[0].set(xlabel="Epoch",ylabel="Original closed-loop probe success",ylim=(0,1.03));axes[0].grid(alpha=.2)
    axes[1].set(xlabel="Epoch",ylabel="Recurrent transition delta L2");axes[1].grid(alpha=.2);axes[1].legend(fontsize=7)
    fig.tight_layout();fig.savefig(root/"diagnostics.png",dpi=180);plt.close(fig)
    # Retention/acquisition plot.
    fig,ax=plt.subplots(figsize=(9,4.8));labels=["original"]+list(names)+["deterministic"]
    retention=[metrics["original"]["retention"]["ood"]["closed_loop"]["task_success"]]+[conditions[n]["summary"]["retention_ood_task_success"]["mean"] for n in names]+[1]
    acquisition=[metrics["original"]["new"]["ood"]["closed_loop"]["acquisition_success"]]+[conditions[n]["summary"]["new_ood_acquisition_success"]["mean"] for n in names]+[1]
    x=np.arange(len(labels));w=.4;ax.bar(x-w/2,retention,w,label="original OOD retention");ax.bar(x+w/2,acquisition,w,label="new OOD acquisition")
    ax.set_xticks(x,["original","GRU","full","output","residual","gated","resid comb","gated comb","DAgger","deterministic"],rotation=35,ha="right")
    ax.set(ylabel="End-to-end success",ylim=(0,1.08));ax.legend();ax.grid(axis="y",alpha=.2);fig.tight_layout();fig.savefig(root/"retention_acquisition.png",dpi=180);plt.close(fig)
    # Combined-objective learning curves.
    fig,ax=plt.subplots(figsize=(7,4.3))
    for mode in ("residual","gated"):
        runs=conditions[f"{mode}_combined"]["runs"]
        for key,label in (("old_word_accuracy","original"),("new_word_accuracy","new")):
            y=np.asarray([[z[key] for z in r["history"]] for r in runs]);x=[z["epoch"] for z in runs[0]["history"]]
            ax.plot(x,y.mean(0),label=f"{mode} {label}");ax.fill_between(x,y.min(0),y.max(0),alpha=.12)
    ax.set(xlabel="Epoch",ylabel="Teacher-forced exact word accuracy",ylim=(0,1.03));ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(root/"learning_curves.png",dpi=180);plt.close(fig)
    # Low-data acquisition.
    fig,ax=plt.subplots(figsize=(7,4.3));labels=[];vals=[];errs=[]
    for n in (64,256,512):
        for mode in ("residual","gated"):
            d=conditions[f"{mode}_combined"] if n==512 else low[n][mode];labels.append(f"{mode}\n{n}")
            vals.append(d["summary"]["new_ood_acquisition_success"]["mean"]);errs.append(d["summary"]["new_ood_acquisition_success"]["std"])
    ax.bar(range(len(labels)),vals,yerr=errs,capsize=3);ax.set_xticks(range(len(labels)),labels);ax.set(ylabel="New OOD task success",ylim=(0,1.08));ax.grid(axis="y",alpha=.2)
    fig.tight_layout();fig.savefig(root/"data_efficiency.png",dpi=180);plt.close(fig)
    print(json.dumps({n:{"retention":conditions[n]["summary"]["retention_ood_task_success"],"acquisition":conditions[n]["summary"]["new_ood_acquisition_success"]} for n in names},indent=2))


if __name__=="__main__":main()
