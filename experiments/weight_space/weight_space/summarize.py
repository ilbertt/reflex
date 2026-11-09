"""Aggregate measured artifacts, add provenance, and reproduce report plots."""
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


def read(path):
    return json.loads(Path(path).read_text())


def mean_std(values):
    return {"mean": float(statistics.mean(values)),
            "std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
            "values": values}


def training_log(path):
    text = Path(path).read_text()
    start = text.find('\n{\n  "condition"')
    if start < 0:
        raise ValueError(f"no training summary in {path}")
    return json.loads(text[start + 1:])


def aggregate_runs(root, condition, limit=0):
    suffix = "" if not limit else f"_n{limit}"
    runs = []
    for seed in (0, 1, 2):
        result = read(root / f"{condition}{suffix}_seed{seed}.json")
        train = training_log(root / f"train_{condition}{suffix}_seed{seed}.log")
        history = read(root / f"history_{condition}{suffix}_seed{seed}.json")
        runs.append({"seed": seed, "evaluation": result, "training": train, "history": history})
    summary = {}
    for split in ("test", "ood"):
        for metric in ("accuracy",):
            summary[f"{split}_action_accuracy"] = mean_std([r["evaluation"]["splits"][split]["teacher_forced"][metric] for r in runs])
        for metric in ("task_success", "protocol_correctness", "recovery_success", "illegal_instruction_rate"):
            summary[f"{split}_{metric}"] = mean_std([r["evaluation"]["splits"][split]["closed_loop"][metric] for r in runs])
    summary["training_runtime_seconds"] = mean_std([r["training"]["runtime_seconds"] for r in runs])
    summary["training_peak_rss_mb"] = mean_std([r["training"]["peak_rss_mb"] for r in runs])
    summary["parameters"] = runs[0]["evaluation"]["parameters"]
    return {"limit_scenarios": limit or 320, "runs": runs, "summary": summary}


def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plots(root, full, low, repair, track_b):
    # Learning curves: identical full data and update budgets.
    fig, ax = plt.subplots(figsize=(7, 4.3))
    for condition, color in (("baseline", "#3465a4"), ("hybrid", "#2e8b57")):
        curves = []
        for run in full[condition]["runs"]:
            h = run["history"]
            curves.append(([r["examples_consumed"] for r in h], [r["val"]["accuracy"] for r in h]))
        x = curves[0][0]
        y = np.asarray([c[1] for c in curves])
        ax.plot(x, y.mean(0), label=condition, color=color, linewidth=2)
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=.18)
    ax.set(xlabel="Training examples consumed", ylabel="Validation action accuracy", ylim=(0, 1.03))
    ax.grid(alpha=.2); ax.legend()
    save_plot(fig, root / "learning_curves.png")

    fig, ax = plt.subplots(figsize=(7, 4.3))
    labels, means, errs, colors = [], [], [], []
    for n in (16, 64, 320):
        for condition in ("baseline", "hybrid"):
            d = full[condition] if n == 320 else low[n][condition]
            labels.append(f"{condition}\n{n} scenarios")
            means.append(d["summary"]["ood_task_success"]["mean"])
            errs.append(d["summary"]["ood_task_success"]["std"])
            colors.append("#3465a4" if condition == "baseline" else "#2e8b57")
    ax.bar(range(len(labels)), means, yerr=errs, capsize=3, color=colors)
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    ax.set(ylabel="OOD end-to-end success", ylim=(0, 1.08))
    ax.grid(axis="y", alpha=.2)
    save_plot(fig, root / "data_efficiency.png")

    fig, ax = plt.subplots(figsize=(7, 4.3))
    names = ["original", "patched", "random_patch", "finetuned"]
    x = np.arange(len(names)); width = .36
    failure = [repair["models"][n]["held_out_failures"]["closed_loop"]["task_success"] for n in names]
    regression = [repair["models"][n]["held_out_regression"]["closed_loop"]["task_success"] for n in names]
    ax.bar(x - width/2, failure, width, label="held-out partial writes")
    ax.bar(x + width/2, regression, width, label="unrelated regression suite")
    ax.set_xticks(x, ["original", "direct patch", "random patch", "fine-tuned"])
    ax.set(ylabel="Task success", ylim=(0, 1.08)); ax.legend(); ax.grid(axis="y", alpha=.2)
    save_plot(fig, root / "repair.png")

    fig, ax = plt.subplots(figsize=(7, 4.3))
    x = np.arange(3); width=.36
    for i, kind in enumerate(("codebook", "structured")):
        runs = [r for r in track_b["runs"] if r["kind"] == kind]
        vals = [[r[split]["word_accuracy"] for split in ("train_seen", "val", "ood")] for r in runs]
        ax.bar(x + (i-.5)*width, np.mean(vals, axis=0), width, yerr=np.std(vals, axis=0), label=kind, capsize=3)
    ax.set_xticks(x, ["seen train words", "unseen validation", "OOD combinations"])
    ax.set(ylabel="Exact 32-bit instruction accuracy", ylim=(0, 1.08)); ax.legend(); ax.grid(axis="y", alpha=.2)
    save_plot(fig, root / "track_b.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="experiments/weight_space")
    args = p.parse_args()
    exp = Path(args.root); root = exp / "results"
    full = {c: aggregate_runs(root, c) for c in ("baseline", "hybrid")}
    low = {n: {c: aggregate_runs(root, c, n) for c in ("baseline", "hybrid")} for n in (16, 64)}
    repair = read(root / "repair/metrics.json")
    track_b = read(root / "track_b/metrics.json")
    programmed = read(root / "programmed.json")
    ckpt = torch.load(exp / "checkpoints/programmed.pt", map_location="cpu", weights_only=False)
    programmed["nonzero_weights"] = int(sum((v != 0).sum() for v in ckpt["state_dict"].values()))
    programmed["weight_sparsity"] = 1 - programmed["nonzero_weights"] / programmed["parameters"]
    hardware = {"chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)),
                "platform": platform.platform(), "python": sys.version.split()[0],
                "torch": torch.__version__, "mps_available": torch.backends.mps.is_available(), "device": "mps"}
    metrics = {"format": 1,
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "hardware": hardware, "dataset": read(root / "data/manifest.json"),
               "model_config": {"input_dim": 65, "hidden_dim": 96, "output_actions": 13,
                                "activation": "ReLU", "parameters": 7597},
               "training_config": {"epochs": 30, "batch": 64, "optimizer": "AdamW",
                                   "lr": 0.003, "weight_decay": 0.0001, "seeds": [0, 1, 2]},
               "programmed": programmed, "baseline": full["baseline"], "hybrid": full["hybrid"],
               "low_data": {str(n): d for n, d in low.items()},
               "random_untrained": read(root / "random_untrained.json"),
               "deterministic": read(root / "deterministic.json"), "repair": repair,
               "track_b": track_b,
               "source_note": "arXiv:2609.12303 is Breaking the Token Ceiling, not a weight-space-programming paper."}
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    plots(root, full, low, repair, track_b)
    print(json.dumps({"baseline_ood": full["baseline"]["summary"]["ood_task_success"],
                      "hybrid_ood": full["hybrid"]["summary"]["ood_task_success"],
                      "programmed_ood": programmed["splits"]["ood"]["closed_loop"]["task_success"],
                      "metrics": str(root / "metrics.json")}, indent=2))


if __name__ == "__main__":
    main()
