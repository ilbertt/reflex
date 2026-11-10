"""Generate all report tables and plots from recorded JSON measurements."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def ms(values):
    values = [float(x) for x in values]
    if not values: return {"mean": None, "std": None, "n": 0}
    return {"mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "n": len(values), "values": values}


def pct(stat):
    if stat["mean"] is None: return "N/A"
    return f"{100 * stat['mean']:.2f}% ± {100 * stat['std']:.2f}"


def oracle_summary(raw):
    result = {}
    for condition in sorted({r["condition"] for r in raw["runs"]}):
        runs = [r for r in raw["runs"] if r["condition"] == condition]
        result[condition] = {"seeds": [r["checkpoint_metadata"]["seed"] for r in runs], "splits": {}}
        for split in runs[0]["splits"]:
            interventions = {}
            for name in raw["methodology"]["interventions"]:
                interventions[name] = {
                    "reference_action_accuracy": ms([r["splits"][split]["reference_state"]["interventions"][name]["action_accuracy"] for r in runs]),
                    "closed_loop_success": ms([r["splits"][split]["closed_loop"][name]["success"] for r in runs]),
                    "oracle_available_fraction": ms([r["splits"][split]["closed_loop"][name]["oracle_available_fraction"] for r in runs]),
                }
            errors = defaultdict(int)
            first = []
            for run in runs:
                baseline = run["splits"][split]["reference_state"]["baseline_first_mismatch"]
                first.append(baseline["operation_correct_rate"])
                for key, value in baseline["error_decomposition"].items(): errors[key] += value
            result[condition]["splits"][split] = {
                "interventions": interventions, "first_mismatch_errors": dict(errors),
                "first_mismatch_operation_correct": ms(first),
            }
    return result


def condition_name(metadata):
    name = metadata["kind"]
    if not metadata.get("provenance", True): name += "_no_provenance"
    if metadata.get("immediate", "compositional") != "compositional": name += "_" + metadata["immediate"]
    if not metadata.get("persistent", True): name += "_feedforward"
    if metadata.get("decoder", "autoregressive") == "chunk": name += "_chunk"
    if metadata.get("train_limit", 1024) != 1024: name += f"_n{metadata['train_limit']}"
    return name


def collect_models(root):
    runs = []
    for path in sorted((root / "results").glob("df_*.json")):
        raw = json.loads(path.read_text())
        if "checkpoint_metadata" not in raw: continue
        metadata = raw["checkpoint_metadata"]
        train_path = root / "checkpoints" / (path.stem + ".train.json")
        history_path = root / "checkpoints" / (path.stem + ".history.json")
        train = json.loads(train_path.read_text()) if train_path.exists() else {}
        history = json.loads(history_path.read_text()) if history_path.exists() else []
        compact = {"name": condition_name(metadata), "seed": metadata["seed"],
                   "metadata": metadata, "parameters": raw["parameters"],
                   "training": train, "history": history, "inference": raw["inference"],
                   "peak_rss_mb": raw["peak_rss_mb"], "splits": {}}
        for split, values in raw["splits"].items():
            compact["splits"][split] = {"teacher_forced": values["teacher_forced"],
                                        "closed_loop": values["closed_loop"]}
            if "handle_permutation" in values:
                compact["splits"][split]["handle_permutation"] = values["handle_permutation"]
        runs.append(compact)
    groups = defaultdict(list)
    for run in runs: groups[run["name"]].append(run)
    aggregate = {}
    for name, values in groups.items():
        entry = {"seeds": sorted(r["seed"] for r in values),
                 "parameters": ms([r["parameters"] for r in values]),
                 "training_seconds": ms([r["training"].get("runtime_seconds") for r in values
                                         if r["training"].get("runtime_seconds") is not None]),
                 "splits": {}}
        for split in ("val", "test", "ood", "critical"):
            selected = [r for r in values if split in r["splits"]]
            if not selected: continue
            entry["splits"][split] = {
                "action_accuracy": ms([r["splits"][split]["teacher_forced"]["action_accuracy"] for r in selected]),
                "operation_accuracy": ms([r["splits"][split]["teacher_forced"]["operation_accuracy"] for r in selected]),
                "src1_accuracy": ms([r["splits"][split]["teacher_forced"]["field_accuracy"]["src1"] for r in selected]),
                "src2_accuracy": ms([r["splits"][split]["teacher_forced"]["field_accuracy"]["src2"] for r in selected]),
                "constant_accuracy": ms([r["splits"][split]["teacher_forced"]["field_accuracy"]["const"] for r in selected]),
                "branch_accuracy": ms([r["splits"][split]["teacher_forced"]["field_accuracy"]["branch"] for r in selected]),
                "execution_success": ms([r["splits"][split]["closed_loop"]["task_success"] for r in selected]),
                "invalid_rate": ms([r["splits"][split]["closed_loop"]["invalid_action_rate"] for r in selected]),
                "premature_halt": ms([r["splits"][split]["closed_loop"]["premature_termination_rate"] for r in selected]),
                "permutation_success": ms([r["splits"][split]["handle_permutation"]["task_success"] for r in selected
                                           if "handle_permutation" in r["splits"][split]]),
            }
            if split == "ood":
                entry["splits"][split]["composition_success"] = ms([
                    r["splits"][split]["closed_loop"]["ood_groups"].get("composition", {}).get("task_success", 0)
                    for r in selected])
            if split == "critical":
                entry["splits"][split]["critical_composition_success"] = ms([
                    r["splits"][split]["closed_loop"]["task_success"] for r in selected])
        aggregate[name] = entry
    return runs, aggregate


def paired_comparisons(root, replicates=5000):
    result = {}
    rng = np.random.default_rng(606)
    for model_name in ("df_pointer", "df_categorical"):
        for split in ("test", "ood"):
            differences = []
            for seed in (0, 1, 2):
                learned_path = root / f"results/{model_name}_seed{seed}.json"
                baseline_path = root / f"results/oracle_interventions_scratch_seed{seed}_{split}_traces.json"
                if not learned_path.exists() or not baseline_path.exists(): continue
                learned_raw = json.loads(learned_path.read_text())
                if "outcomes" not in learned_raw["splits"][split]: continue
                learned = {r["scenario_id"]: r["success"] for r in learned_raw["splits"][split]["outcomes"]}
                baseline = {r["scenario_id"]: r["success"] for r in json.loads(baseline_path.read_text())}
                ids = sorted(set(learned) & set(baseline))
                differences.append(np.asarray([learned[i] - baseline[i] for i in ids], dtype=float))
            if len(differences) != 3: continue
            matrix = np.stack(differences)
            samples = np.empty(replicates)
            for i in range(replicates):
                indices = rng.integers(0, matrix.shape[1], matrix.shape[1])
                samples[i] = matrix[:, indices].mean()
            result[f"{model_name}_minus_scratch_{split}"] = {
                "difference": float(matrix.mean()),
                "ci95": [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))],
                "scenarios": matrix.shape[1], "seeds": 3,
                "method": "paired scenario-cluster bootstrap, all paired seeds retained",
            }
    return result


def generate_plots(root, runs, oracle, chunks):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    plot_dir = root / "results/plots"; plot_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    # Primary learning curves.
    fig, ax = plt.subplots(figsize=(8, 5))
    for run in runs:
        if run["name"] not in ("df_pointer", "df_categorical") or run["seed"] != 0: continue
        ax.plot([x["epoch"] for x in run["history"]],
                [100 * x["execution_32"]["task_success"] for x in run["history"]],
                marker="o", label=run["name"])
    ax.set(xlabel="Epoch", ylabel="Validation-32 execution success (%)", title="Learning curves")
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
    path = plot_dir / "learning_curves.png"; fig.savefig(path, dpi=160); plt.close(fig); generated.append(str(path))
    primary = [r for r in runs if r["name"] in ("df_pointer", "df_categorical") and r["seed"] == 0]
    if primary:
        fig, ax = plt.subplots(figsize=(8, 5))
        names = [r["name"] for r in primary]
        x = np.arange(len(names)); width = .25
        for j, split in enumerate(("test", "ood", "critical")):
            values = [100 * r["splits"][split]["closed_loop"]["task_success"] for r in primary]
            ax.bar(x + (j - 1) * width, values, width, label=split)
        ax.set_xticks(x, names); ax.set_ylabel("Execution success (%)")
        ax.set_title("Seed-0 execution comparison"); ax.legend(); fig.tight_layout()
        path = plot_dir / "execution_success.png"; fig.savefig(path, dpi=160); plt.close(fig); generated.append(str(path))
        pointer = next((r for r in primary if r["name"] == "df_pointer"), primary[0])
        fields = pointer["splits"]["test"]["teacher_forced"]["field_accuracy"]
        names_f = [n for n in ("src1", "src2", "const", "branch") if fields.get(n) is not None]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(names_f, [100 * fields[n] for n in names_f]); ax.set_ylabel("Test teacher-forced accuracy (%)")
        ax.set_title("Pointer/controller field accuracy"); fig.tight_layout()
        path = plot_dir / "pointer_accuracy.png"; fig.savefig(path, dpi=160); plt.close(fig); generated.append(str(path))
        horizons = pointer["splits"]["test"]["closed_loop"]["success_by_execution_length"]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(list(horizons), [100 * x["task_success"] for x in horizons.values()])
        ax.set(xlabel="Dataflow reference actions", ylabel="Test success (%)", title="Success versus execution length")
        fig.tight_layout(); path = plot_dir / "success_by_length.png"; fig.savefig(path, dpi=160); plt.close(fig); generated.append(str(path))
    # Oracle execution effects.
    fig, ax = plt.subplots(figsize=(11, 5))
    names = list(oracle["scratch"]["splits"]["test"]["interventions"])
    x = np.arange(len(names)); width = .36
    for offset, condition in enumerate(("scratch", "token")):
        values = [100 * oracle[condition]["splits"]["test"]["interventions"][n]["closed_loop_success"]["mean"] for n in names]
        ax.bar(x + (offset - .5) * width, values, width, label=condition)
    ax.set_xticks(x, names, rotation=35, ha="right"); ax.set_ylabel("Test execution success (%)")
    ax.set_title("Closed-loop operand oracle interventions"); ax.legend(); fig.tight_layout()
    path = plot_dir / "oracle_interventions.png"; fig.savefig(path, dpi=160); plt.close(fig); generated.append(str(path))
    if chunks:
        conditions = chunks.get("conditions", {})
        if conditions:
            fig, ax = plt.subplots(figsize=(9, 5))
            names = list(conditions)
            values = [100 * conditions[n]["summary"]["task_success"] for n in names]
            ax.bar(np.arange(len(names)), values); ax.set_xticks(np.arange(len(names)), names, rotation=35, ha="right")
            ax.set_ylabel("Execution success (%)"); ax.set_title("Structured action chunk decoding")
            fig.tight_layout(); path = plot_dir / "chunk_decoding.png"; fig.savefig(path, dpi=160); plt.close(fig); generated.append(str(path))
    return generated


def markdown(metrics):
    lines = ["# Generated Experiment 6B measurements", "",
             "All values below are read from recorded JSON; sample standard deviations are over seeds.", "",
             "## Closed-loop oracle diagnosis", "",
             "| Conditioning | Split | Intervention | Reference action | Execution success |", "|---|---|---|---:|---:|"]
    for condition, values in metrics["oracle"]["conditions"].items():
        for split, split_values in values["splits"].items():
            for name, measurement in split_values["interventions"].items():
                lines.append(f"| {condition} | {split} | {name} | {pct(measurement['reference_action_accuracy'])} | {pct(measurement['closed_loop_success'])} |")
    lines += ["", "## Learned controllers", "",
              "| Controller | Seeds | Test action | Test success | OOD success | Composition | Critical | Permuted test |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, value in metrics["models"]["aggregate"].items():
        test = value["splits"].get("test"); ood = value["splits"].get("ood")
        if not test or not ood: continue
        critical = value["splits"].get("critical", {}).get("critical_composition_success", {"mean": None, "std": None})
        lines.append(f"| {name} | {len(value['seeds'])} | {pct(test['action_accuracy'])} | {pct(test['execution_success'])} | {pct(ood['execution_success'])} | {pct(ood['composition_success'])} | {pct(critical)} | {pct(test['permutation_success'])} |")
    if metrics.get("paired_comparisons"):
        lines += ["", "## Paired differences versus same-seed scratch", "",
                  "| Comparison | Difference | 95% scenario-cluster interval |", "|---|---:|---:|"]
        for name, value in metrics["paired_comparisons"].items():
            lines.append(f"| {name} | {100*value['difference']:.2f} pp | [{100*value['ci95'][0]:.2f}, {100*value['ci95'][1]:.2f}] pp |")
    if metrics.get("handle_relabeling"):
        lines += ["", "## Actual VM-handle relabeling", "",
                  "| Controller | Seed | Test success | OOD success |", "|---|---:|---:|---:|"]
        for run in metrics["handle_relabeling"]["runs"]:
            lines.append(f"| {run['kind']} | {run['seed']} | {100*run['splits']['test']['task_success']:.2f}% | {100*run['splits']['ood']['task_success']:.2f}% |")
    if metrics.get("chunks"):
        lines += ["", "## Chunk decoding", "", "| Condition | Success | Chunk validity | Action validity | Mean rollout ms |", "|---|---:|---:|---:|---:|"]
        for name, value in metrics["chunks"].get("conditions", {}).items():
            s = value["summary"]
            lines.append(f"| {name} | {100*s['task_success']:.2f}% | {100*s['chunk_validity']:.2f}% | {100*s['generated_action_validity']:.2f}% | {s['mean_rollout_ms']:.3f} |")
    return "\n".join(lines) + "\n"


def run(root):
    root = Path(root)
    oracle_raw = json.loads((root / "results/oracle_interventions.json").read_text())
    oracle = oracle_summary(oracle_raw)
    runs, aggregate = collect_models(root)
    chunk_path = root / "results/chunk_test.json"
    chunks = json.loads(chunk_path.read_text()) if chunk_path.exists() else None
    chunk_critical_path = root / "results/chunk_critical.json"
    chunk_critical = json.loads(chunk_critical_path.read_text()) if chunk_critical_path.exists() else None
    metrics = {"base_git_commit": "a7579b63909b506fccbf7a150d15b801ff63c953",
               "methodology": oracle_raw["methodology"],
               "dataset": json.loads((root / "results/data/manifest.json").read_text()),
               "oracle": {"conditions": oracle, "runtime_seconds": oracle_raw["runtime_seconds"],
                          "peak_rss_mb": oracle_raw["peak_rss_mb"], "raw": "oracle_interventions.json"},
               "models": {"runs": runs, "aggregate": aggregate},
               "chunks": chunks, "chunks_critical": chunk_critical,
               "rv32i": json.loads((root / "results/rv32_differential.json").read_text())}
    neural_rv = root / "results/neural_rv32_traces.json"
    if neural_rv.exists(): metrics["neural_rv32i"] = json.loads(neural_rv.read_text())
    register_critical = root / "results/register_critical.json"
    if register_critical.exists(): metrics["register_critical"] = json.loads(register_critical.read_text())
    relabeling = root / "results/handle_relabeling.json"
    if relabeling.exists(): metrics["handle_relabeling"] = json.loads(relabeling.read_text())
    for name in ("device_benchmark", "deterministic"):
        path = root / f"results/{name}.json"
        if path.exists(): metrics[name] = json.loads(path.read_text())
    metrics["paired_comparisons"] = paired_comparisons(root)
    (root / "results/metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (root / "results/oracle_summary.json").write_text(json.dumps(oracle, indent=2) + "\n")
    (root / "results/summary.md").write_text(markdown(metrics))
    metrics["plots"] = generate_plots(root, runs, oracle, chunks)
    # Rewrite after plot generation so the artifact list is recorded.
    (root / "results/metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="experiments/neural_dataflow_execution")
    args = parser.parse_args()
    result = run(args.root)
    print(json.dumps({"models": len(result["models"]["runs"]),
                      "conditions": list(result["models"]["aggregate"]),
                      "plots": result["plots"]}, indent=2))


if __name__ == "__main__": main()
