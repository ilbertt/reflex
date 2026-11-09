"""Aggregate measured runs, paired comparisons, plots, and metrics.json."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from . import CONDITIONS, MODEL_NAMES, PRIMARY_CONDITIONS


def mean_std(values):
    values = [float(x) for x in values]
    return {"mean": float(np.mean(values)) if values else None,
            "sample_std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0 if values else None,
            "n": len(values), "values": values}


def pct(stat):
    if stat["mean"] is None: return "N/A"
    return f"{100 * stat['mean']:.2f}% ± {100 * stat['sample_std']:.2f}"


def seconds(stat):
    return f"{stat['mean']:.1f} ± {stat['sample_std']:.1f} s"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def paired_bootstrap(condition_runs, scratch_runs, split, group=None, repeats=5000):
    """Paired scenario-cluster bootstrap, retaining all seed pairs per scenario."""
    if len(condition_runs) != len(scratch_runs) or not condition_runs: return None
    per_seed = []
    for condition, scratch in zip(condition_runs, scratch_runs):
        def outcomes(run):
            rows = run["evaluation"]["splits"][split].get("outcomes", [])
            if group is not None:
                rows = [r for r in rows if r["ood_group"] == group]
            return {r["scenario_id"]: float(r["success"]) for r in rows}
        c, s = outcomes(condition), outcomes(scratch)
        ids = sorted(set(c) & set(s))
        if not ids: return None
        per_seed.append((ids, np.asarray([c[i] - s[i] for i in ids])))
    ids = per_seed[0][0]
    if any(x[0] != ids for x in per_seed): return None
    differences = np.stack([x[1] for x in per_seed])
    rng = np.random.default_rng(20261109)
    estimates = []
    for _ in range(repeats):
        selected = rng.integers(0, len(ids), len(ids))
        estimates.append(float(differences[:, selected].mean()))
    return {"difference_in_success_probability": float(differences.mean()),
            "paired_scenarios": len(ids), "paired_seeds": len(per_seed),
            "cluster_bootstrap_95_percentile_interval": [float(np.percentile(estimates, 2.5)),
                                                          float(np.percentile(estimates, 97.5))],
            "method": "5000 scenario-cluster resamples; all paired seeds retained; exploratory with only three seeds"}


def text_cohort_comparison(runs, text):
    ids = {r["scenario_id"] for r in text.get("rows", [])}
    if not ids: return {}
    text_by_group = text["summary"]["groups"]
    result = {"cohort_size": len(ids), "text_to_code": text["summary"]}
    for condition, values in runs.items():
        direct = []
        for run in values:
            seed0 = [r for r in run["evaluation"]["splits"].values()]
            rows = []
            for split in ("test", "ood"):
                rows.extend(run["evaluation"]["splits"][split].get("outcomes", []))
            selected = [r for r in rows if r["scenario_id"] in ids]
            if not selected: continue
            direct.append({"seed": run["training"]["seed"],
                           "task_success": float(np.mean([r["success"] for r in selected])),
                           "mean_rollout_ms": float(np.mean([r["elapsed_seconds"] for r in selected]) * 1000),
                           "mean_controller_forwards": float(np.mean([r["forward_passes"] for r in selected])),
                           "scenarios": len(selected)})
        if direct:
            result[condition] = {"seeds": direct, "task_success": mean_std([x["task_success"] for x in direct]),
                                 "mean_rollout_ms": mean_std([x["mean_rollout_ms"] for x in direct])}
    return result


def make_plots(root: Path, runs, histories, aggregate):
    plots = root / "results" / "plots"; plots.mkdir(parents=True, exist_ok=True)
    colors = dict(zip(CONDITIONS, plt.cm.tab10.colors))
    # Learning: action and 32-task closed-loop validation are deliberately separate.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for condition in PRIMARY_CONDITIONS:
        for history in histories.get(condition, [])[:1]:
            axes[0].plot([h["epoch"] for h in history], [h["action_accuracy"] for h in history],
                         marker="o", label=condition, color=colors[condition])
            axes[1].plot([h["epoch"] for h in history], [h["execution_32"]["task_success"] for h in history],
                         marker="o", label=condition, color=colors[condition])
    axes[0].set(title="Teacher-forced validation accuracy (seed 0)", xlabel="Epoch", ylabel="Exact action accuracy")
    axes[1].set(title="Closed-loop validation, same 32 tasks (seed 0)", xlabel="Epoch", ylabel="Execution success")
    for ax in axes: ax.grid(alpha=.25); ax.set_ylim(bottom=0)
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(plots / "learning_curves.png", dpi=160); plt.close(fig)

    labels = PRIMARY_CONDITIONS
    test = [100 * aggregate[c]["test_success"]["mean"] for c in labels]
    ood = [100 * aggregate[c]["ood_success"]["mean"] for c in labels]
    x = np.arange(len(labels)); width = .36
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - width / 2, test, width, label="Test")
    ax.bar(x + width / 2, ood, width, label="OOD")
    ax.set_xticks(x, labels, rotation=20); ax.set_ylabel("Execution success (%)")
    ax.set_title("Mean end-to-end success over three seeds"); ax.legend(); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(plots / "execution_success.png", dpi=160); plt.close(fig)

    groups = ["registers", "values", "long", "memory", "composition", "paraphrase"]
    fig, ax = plt.subplots(figsize=(11, 5))
    width = .8 / len(labels)
    for j, condition in enumerate(labels):
        values = [100 * aggregate[c]["ood_groups"][g]["mean"] if aggregate[c]["ood_groups"][g]["mean"] is not None else 0
                  for g in groups for c in [condition]]
        ax.bar(np.arange(len(groups)) + (j - (len(labels) - 1) / 2) * width, values,
               width, label=condition)
    ax.set_xticks(np.arange(len(groups)), groups); ax.set_ylabel("Execution success (%)")
    ax.set_title("OOD shifts (three-seed means)"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(plots / "ood_composition.png", dpi=160); plt.close(fig)

    horizons = ["01-08", "09-24", "25-48", "49-96", "97+"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for condition in labels:
        action = []
        success = []
        for horizon in horizons:
            action_runs = [r["evaluation"]["splits"]["test"]["teacher_forced"]["accuracy_by_execution_length"].get(horizon, {}).get("action_accuracy", np.nan)
                           for r in runs[condition]]
            success_runs = [r["evaluation"]["splits"]["test"]["closed_loop"]["success_by_execution_length"].get(horizon, {}).get("task_success", np.nan)
                            for r in runs[condition]]
            action.append(np.nanmean(action_runs) if not np.all(np.isnan(action_runs)) else np.nan)
            success.append(np.nanmean(success_runs) if not np.all(np.isnan(success_runs)) else np.nan)
        axes[0].plot(horizons, action, marker="o", label=condition)
        axes[1].plot(horizons, success, marker="o", label=condition)
    axes[0].set(title="Action accuracy by reference horizon", ylabel="Accuracy", xlabel="Reference steps")
    axes[1].set(title="Execution success by reference horizon", ylabel="Success", xlabel="Reference steps")
    for ax in axes: ax.grid(alpha=.25); ax.tick_params(axis="x", rotation=30)
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(plots / "accuracy_vs_execution_length.png", dpi=160); plt.close(fig)

    diagnostics = []
    for condition in ("latent", "latent_distill"):
        path = root / "results" / f"{condition}_seed0.diagnostics.json"
        if path.exists(): diagnostics.append((condition, json.loads(path.read_text())))
    if diagnostics:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        axes[0].bar([x[0] for x in diagnostics],
                    [x[1]["collapse_test"]["mean_off_diagonal_cosine"] for x in diagnostics])
        axes[0].set_title("Latent plan similarity (lower means less collapse)")
        axes[0].set_ylabel("Mean off-diagonal cosine")
        modes = ["normal", "zero", "reverse"]
        for condition, diag in diagnostics:
            axes[1].plot(modes, [diag["plan_use_ablation_same_cohort"][m]["task_success"] for m in modes],
                         marker="o", label=condition)
        axes[1].set(title="Plan-use ablation on 64 test tasks", ylabel="Execution success")
        axes[1].legend(); axes[1].grid(alpha=.25)
        fig.tight_layout(); fig.savefig(plots / "latent_diagnostics.png", dpi=160); plt.close(fig)


def summarize(root: Path):
    results = root / "results"
    runs = {condition: [] for condition in CONDITIONS}
    for condition in CONDITIONS:
        for seed in range(3):
            path = results / f"{condition}_seed{seed}.json"
            train_path = root / "checkpoints" / f"{condition}_seed{seed}.train.json"
            history_path = root / "checkpoints" / f"{condition}_seed{seed}.history.json"
            if path.exists() and train_path.exists():
                runs[condition].append({"evaluation": json.loads(path.read_text()),
                                        "training": json.loads(train_path.read_text()),
                                        "source": path.name})
    histories = {c: [json.loads((root / "checkpoints" / f"{c}_seed{s}.history.json").read_text())
                     for s in range(3) if (root / "checkpoints" / f"{c}_seed{s}.history.json").exists()]
                 for c in CONDITIONS}
    aggregate = {}
    for condition, values in runs.items():
        if not values: continue
        def collect(split, section, metric):
            return [r["evaluation"]["splits"][split][section][metric] for r in values]
        groups = {}
        for group in ("registers", "values", "long", "memory", "composition", "paraphrase"):
            groups[group] = mean_std([r["evaluation"]["splits"]["ood"]["closed_loop"]["ood_groups"].get(group, {}).get("task_success")
                                      for r in values if group in r["evaluation"]["splits"]["ood"]["closed_loop"]["ood_groups"]])
        family_names = sorted({name for r in values for name in r["evaluation"]["splits"]["test"]["closed_loop"]["families"]})
        test_families = {name: mean_std([r["evaluation"]["splits"]["test"]["closed_loop"]["families"][name]["task_success"]
                                         for r in values if name in r["evaluation"]["splits"]["test"]["closed_loop"]["families"]])
                         for name in family_names}
        horizon_names = ("01-08", "09-24", "25-48", "49-96", "97+")
        test_horizons = {}
        for name in horizon_names:
            selected = [r["evaluation"]["splits"]["test"]["closed_loop"]["success_by_execution_length"][name]["task_success"]
                        for r in values if name in r["evaluation"]["splits"]["test"]["closed_loop"]["success_by_execution_length"]]
            test_horizons[name] = mean_std(selected)
        aggregate[condition] = {
            "runs": len(values),
            "parameters": mean_std([r["evaluation"]["parameters"] for r in values]),
            "inference_parameters": mean_std([r["evaluation"]["inference_parameters"] for r in values]),
            "test_action_accuracy": mean_std(collect("test", "teacher_forced", "action_accuracy")),
            "test_success": mean_std(collect("test", "closed_loop", "task_success")),
            "ood_action_accuracy": mean_std(collect("ood", "teacher_forced", "action_accuracy")),
            "ood_success": mean_std(collect("ood", "closed_loop", "task_success")),
            "ood_groups": groups,
            "test_invalid_action_rate": mean_std(collect("test", "closed_loop", "invalid_action_rate")),
            "test_premature_termination_rate": mean_std(collect("test", "closed_loop", "premature_termination_rate")),
            "test_alternative_paths": mean_std(collect("test", "closed_loop", "successful_alternative_paths")),
            "test_families": test_families,
            "test_success_by_execution_length": test_horizons,
            "inference_step_us": mean_std([r["evaluation"]["inference"]["single_step_us"] for r in values]),
            "training_seconds": mean_std([r["training"]["runtime_seconds"] for r in values]),
            "training_examples": mean_std([r["training"]["examples_consumed"] for r in values]),
            "peak_rss_mb": mean_std([max(r["training"]["peak_rss_mb"], r["evaluation"]["peak_rss_mb"]) for r in values]),
        }
    comparisons = {}
    if runs["scratch"]:
        for condition in CONDITIONS[1:]:
            if runs[condition]:
                comparisons[condition] = {
                    "test_vs_scratch": paired_bootstrap(runs[condition], runs["scratch"], "test"),
                    "ood_vs_scratch": paired_bootstrap(runs[condition], runs["scratch"], "ood"),
                    "composition_vs_scratch": paired_bootstrap(runs[condition], runs["scratch"], "ood", "composition"),
                }
    representation_control_comparisons = {}
    for name, left, right in (("static_vs_shuffled", "static", "static_shuffled"),
                              ("static_vs_random", "static", "static_random"),
                              ("token_vs_shuffled", "token", "token_shuffled")):
        if runs[left] and runs[right]:
            representation_control_comparisons[name] = {
                "test": paired_bootstrap(runs[left], runs[right], "test"),
                "ood": paired_bootstrap(runs[left], runs[right], "ood"),
            }
    text_path = results / "text_to_code.json"
    text = json.loads(text_path.read_text()) if text_path.exists() and "summary" in json.loads(text_path.read_text()) else None
    if text:
        from .text_baseline import summarize_text
        text["summary"] = summarize_text(text["rows"])
        text_path.write_text(json.dumps(text, indent=2) + "\n")
    text_comparison = text_cohort_comparison(runs, text) if text else {}
    lowdata = {}
    for condition in ("scratch", "static", "latent"):
        entries = []
        for seed in range(3):
            path = results / f"{condition}_n256_seed{seed}.json"
            train_path = root / "checkpoints" / f"{condition}_n256_seed{seed}.train.json"
            if path.exists():
                evaluation = json.loads(path.read_text())
                training = json.loads(train_path.read_text())
                entries.append({"seed": seed, "test_success": evaluation["splits"]["test"]["closed_loop"]["task_success"],
                                "ood_success": evaluation["splits"]["ood"]["closed_loop"]["task_success"],
                                "test_action_accuracy": evaluation["splits"]["test"]["teacher_forced"]["action_accuracy"],
                                "runtime_seconds": training["runtime_seconds"]})
        if entries:
            lowdata[condition] = {"runs": entries,
                                  "test_success": mean_std([x["test_success"] for x in entries]),
                                  "ood_success": mean_std([x["ood_success"] for x in entries])}
    dataset_manifest = json.loads((results / "data" / "manifest.json").read_text())
    representation_manifest = json.loads((results / "representations" / "manifest.json").read_text())
    # Per-scenario outcomes remain in raw source files; do not duplicate tens
    # of megabytes inside aggregate metrics after paired statistics are computed.
    serialized_runs = copy.deepcopy(runs)
    for condition_runs in serialized_runs.values():
        for run in condition_runs:
            for split_metrics in run["evaluation"].get("splits", {}).values():
                split_metrics.pop("outcomes", None)
    auxiliary_results = {}
    for name in ("backbone_benchmark", "device_benchmark", "rv32_differential",
                 "latent_seed0.diagnostics", "latent_distill_seed0.diagnostics"):
        path = results / f"{name}.json"
        if path.exists():
            auxiliary_results[name] = json.loads(path.read_text())
    metrics = {
        "experiment": "Reflex Experiment 5: Cross-Representation Distillation",
        "format": 1,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
        "hardware": {"platform": platform.platform(), "machine": platform.machine(),
                     "python": platform.python_version(), "torch": torch.__version__,
                     "mps_available": torch.backends.mps.is_available(),
                     "target": "Apple MacBook Pro M3 Pro, 18 GB unified memory"},
        "dataset": dataset_manifest,
        "frozen_backbone": representation_manifest,
        "configuration": {"seeds": [0, 1, 2], "conditions": CONDITIONS,
                          "primary_conditions": PRIMARY_CONDITIONS, "epochs": 35,
                          "controller": "NCM register attention, hidden=96, recurrent=128, latent plans=8",
                          "curriculum": "epochs 0-4 <=24 steps; 5-9 <=48; all thereafter",
                          "evaluation": "teacher-forced plus closed-loop val/test/six-group OOD; final state authoritative"},
        "aggregate": aggregate,
        "paired_comparisons_to_scratch": comparisons,
        "pretrained_vs_representation_controls": representation_control_comparisons,
        "sample_efficiency_256": lowdata,
        "text_to_code_cohort": text_comparison,
        "auxiliary_results": auxiliary_results,
        "runs": serialized_runs,
        "learning_histories": histories,
        "source_integrity": {p.name: sha(p) for p in results.glob("*_seed*.json")},
    }
    (results / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    lines = ["# Measured summary", "", "Values are means ± sample standard deviation over three seeds.", "",
             "| Condition | Inference params | Test action | Test success | OOD action | OOD success | Composition | Paraphrase | Train time |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for condition in CONDITIONS:
        if condition not in aggregate: continue
        a = aggregate[condition]
        lines.append(f"| {condition} | {a['inference_parameters']['mean']:,.0f} | {pct(a['test_action_accuracy'])} | "
                     f"{pct(a['test_success'])} | {pct(a['ood_action_accuracy'])} | {pct(a['ood_success'])} | "
                     f"{pct(a['ood_groups']['composition'])} | {pct(a['ood_groups']['paraphrase'])} | {seconds(a['training_seconds'])} |")
    lines.extend(["", "## OOD success by shift", "", "| Condition | Registers | Values | Longer | Memory | Composition | Paraphrase |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for condition in PRIMARY_CONDITIONS:
        if condition in aggregate:
            lines.append("| " + condition + " | " + " | ".join(pct(aggregate[condition]["ood_groups"][g]) for g in
                         ("registers", "values", "long", "memory", "composition", "paraphrase")) + " |")
    if lowdata:
        lines.extend(["", "## Sample efficiency: 256 training scenarios", "", "| Condition | Test success | OOD success |",
                      "|---|---:|---:|"])
        for condition, a in lowdata.items(): lines.append(f"| {condition} | {pct(a['test_success'])} | {pct(a['ood_success'])} |")
    if text:
        lines.extend(["", "## Same 90-task text-to-code cohort", "",
                      f"Text-to-code: {100 * text['summary']['task_success']:.2f}% success, "
                      f"{100 * text['summary']['compile_rate']:.2f}% compile rate, "
                      f"{text['summary']['mean_generation_seconds']:.2f} s/task, "
                      f"{text['summary']['mean_generated_tokens']:.1f} generated tokens/task.", "",
                      "| Direct condition | Success on same cohort | Mean closed-loop latency |",
                      "|---|---:|---:|"])
        for condition in PRIMARY_CONDITIONS:
            if condition in text_comparison:
                a = text_comparison[condition]
                lines.append(f"| {condition} | {pct(a['task_success'])} | {a['mean_rollout_ms']['mean']:.2f} ms |")
    (results / "summary.md").write_text("\n".join(lines) + "\n")
    if all(c in aggregate for c in PRIMARY_CONDITIONS):
        make_plots(root, runs, histories, aggregate)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="experiments/cross_representation_distillation")
    args = parser.parse_args()
    metrics = summarize(Path(args.root))
    print(json.dumps(metrics["aggregate"], indent=2))


if __name__ == "__main__": main()
