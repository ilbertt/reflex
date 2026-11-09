"""Aggregate raw seed-level measurements without hiding variance."""
from __future__ import annotations

import json
from pathlib import Path
import re
import statistics
import platform
import subprocess

import numpy as np
import torch


def mean_std(values):
    values = [float(x) for x in values if x is not None]
    return {"mean": statistics.mean(values) if values else None,
            "std": statistics.stdev(values) if len(values) > 1 else 0.0 if values else None,
            "n": len(values)}


def pct(entry):
    if not entry or entry.get("mean") is None: return "N/A"
    return f"{100 * entry['mean']:.2f}% ± {100 * (entry['std'] or 0):.2f}"


def main(root="experiments/neural_compute_machine"):
    root = Path(root); results = root / "results"
    pattern = re.compile(r"(ncm_attention|ncm_categorical|rv32)_n(64|256|1024)_seed([012])\.json$")
    runs = []
    for path in sorted(results.glob("*.json")):
        match = pattern.match(path.name)
        if not match: continue
        kind, limit, seed = match.group(1), int(match.group(2)), int(match.group(3))
        evaluation = json.loads(path.read_text())
        train_path = root / "checkpoints" / f"{kind}_n{limit}_seed{seed}.train.json"
        training = json.loads(train_path.read_text()) if train_path.exists() else {}
        history_path = root / "checkpoints" / f"{kind}_n{limit}_seed{seed}.history.json"
        history = json.loads(history_path.read_text()) if history_path.exists() else []
        runs.append({"kind": kind, "train_scenarios": limit, "seed": seed,
                     "training": training, "history": history, "evaluation": evaluation})
    aggregate = {}
    for kind in ("ncm_attention", "ncm_categorical", "rv32"):
        for limit in (64, 256, 1024):
            selected = [r for r in runs if r["kind"] == kind and r["train_scenarios"] == limit]
            if not selected: continue
            def values(split, section, metric):
                return [r["evaluation"]["splits"][split][section][metric] for r in selected]
            entry = {"seeds": [r["seed"] for r in selected],
                     "parameters": selected[0]["evaluation"]["parameters"],
                     "test_action_accuracy": mean_std(values("test", "teacher_forced", "action_accuracy")),
                     "test_task_success": mean_std(values("test", "closed_loop", "task_success")),
                     "ood_action_accuracy": mean_std(values("ood", "teacher_forced", "action_accuracy")),
                     "ood_task_success": mean_std(values("ood", "closed_loop", "task_success")),
                     "test_composition_success": mean_std(values("test", "closed_loop", "composition_success")),
                     "ood_invalid_action_rate": mean_std(values("ood", "closed_loop", "invalid_action_rate")),
                     "ood_mean_actions_success": mean_std(values("ood", "closed_loop", "mean_actions_success")),
                     "ood_mean_forwards_completed": mean_std(values("ood", "closed_loop", "mean_forwards_completed")),
                     "validation_action_epoch5": mean_std([next((h["action_accuracy"] for h in r["history"] if h["epoch"] == 5), None) for r in selected]),
                     "validation_action_epoch25": mean_std([next((h["action_accuracy"] for h in r["history"] if h["epoch"] == 25), None) for r in selected]),
                     "training_seconds": mean_std([r["training"].get("runtime_seconds") for r in selected]),
                     "peak_rss_mb_max": max([r["training"].get("peak_rss_mb", 0) for r in selected] +
                                            [r["evaluation"].get("peak_rss_mb", 0) for r in selected]),
                     "inference_step_us": mean_std([r["evaluation"]["inference"]["single_step_us"] for r in selected]),
                     "ood_groups": {}, "test_families": {}, "ood_families": {}}
            for split, key in (("test", "test_families"), ("ood", "ood_families")):
                family_sets = [r["evaluation"]["splits"][split]["closed_loop"].get("families", {})
                               for r in selected]
                for family in sorted(set().union(*(set(x) for x in family_sets))):
                    entry[key][family] = mean_std([x[family]["task_success"] for x in family_sets if family in x])
            for group in ("registers", "values", "long", "memory", "composition"):
                entry["ood_groups"][group] = mean_std([
                    r["evaluation"]["splits"]["ood"]["closed_loop"]["ood_groups"][group]["task_success"]
                    for r in selected])
            aggregate[f"{kind}_n{limit}"] = entry
    manifest_path = results / "data" / "manifest.json"
    output = {"runs": runs, "aggregate": aggregate,
              "environment": {"python": platform.python_version(), "torch": torch.__version__,
                              "numpy": np.__version__, "platform": platform.platform(),
                              "machine": platform.machine(),
                              "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()},
              "data_manifest": json.loads(manifest_path.read_text()) if manifest_path.exists() else None}
    for name in ("deterministic", "rv32_differential", "device_benchmark",
                 "search_attention_registers_seed0", "search_attention_composition_seed0",
                 "ncm_attention_distilled_seed0", "ncm_attention_distilled_seed0_full"):
        path = results / f"{name}.json"
        if path.exists(): output[name] = json.loads(path.read_text())
    (results / "metrics.json").write_text(json.dumps(output, indent=2) + "\n")

    lines = ["# Measured summary", "", "Values are mean ± sample standard deviation over three seeds.",
             "", "## Full-data comparison", "",
             "| Controller | Params | Test action | Test success | OOD action | OOD success | Held-out compositions | Train s/step |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for kind in ("ncm_attention", "ncm_categorical", "rv32"):
        e = aggregate.get(f"{kind}_n1024")
        if not e: continue
        train = e["training_seconds"]["mean"]
        lines.append(f"| {kind} | {e['parameters']:,} | {pct(e['test_action_accuracy'])} | "
                     f"{pct(e['test_task_success'])} | {pct(e['ood_action_accuracy'])} | "
                     f"{pct(e['ood_task_success'])} | {pct(e['ood_groups']['composition'])} | "
                     f"{train:.1f} / {e['inference_step_us']['mean']:.0f} µs |")
    lines += ["", "## OOD success by shift (full data)", "",
              "| Controller | Registers | Values | Longer | Memory | Compositions |",
              "|---|---:|---:|---:|---:|---:|"]
    for kind in ("ncm_attention", "ncm_categorical", "rv32"):
        e = aggregate.get(f"{kind}_n1024")
        if not e: continue
        lines.append(f"| {kind} | " + " | ".join(pct(e["ood_groups"][g]) for g in
                     ("registers", "values", "long", "memory", "composition")) + " |")
    lines += ["", "## Sample efficiency (OOD execution success)", "",
              "| Training scenarios | NCM attention | NCM categorical | RV32I |", "|---:|---:|---:|---:|"]
    for limit in (64, 256, 1024):
        lines.append(f"| {limit} | " + " | ".join(pct(aggregate.get(f"{k}_n{limit}", {}).get("ood_task_success"))
                     for k in ("ncm_attention", "ncm_categorical", "rv32")) + " |")
    (results / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__": main()
