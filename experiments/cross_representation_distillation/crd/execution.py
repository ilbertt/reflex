"""Closed-loop task-only execution; final machine semantics are authoritative."""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

from ncm.model import decode
from ncm.observations import action_target, ncm_observation, task_arrays
from ncm.programs import Scenario, load_split
from ncm.train import prepare
from ncm.vm import MAX_PC
from .backbone import RepCache
from .model import ConditionedController, load_conditioned
from .train import action_accuracy


def _reference_trajectory(scenario: Scenario):
    machine = scenario.initial_machine()
    states = [machine.state_dict()]
    actions = []
    while not machine.halted:
        action = scenario.program[machine.pc]
        actions.append(action_target(action))
        machine.step(action)
        states.append(machine.state_dict())
    return actions, states


def _same_state(a: dict, b: dict) -> bool:
    # Ignore feedback metadata when comparing architectural machine state.
    keys = ("regs", "memory", "pc", "steps", "halted")
    return all(a[k] == b[k] for k in keys)


@torch.no_grad()
def rollout(model: ConditionedController, scenario: Scenario, cache: RepCache | None,
            device: str = "cpu", max_steps: int = MAX_PC, capture: bool = False,
            plan_ablation: str | None = None) -> dict:
    model.eval()
    arrays = task_arrays(scenario, False)
    task = {name: torch.from_numpy(value[None]).to(device) for name, value in arrays.items()}
    initial_values, initial_feedback = ncm_observation(scenario.initial_machine())
    initial_tensor = torch.from_numpy(initial_values[None]).to(device)
    reps = cache.batch([scenario.scenario_id], model.condition, device) if cache is not None else None
    context, condition = model.prepare_condition(task, reps, initial_tensor)
    if plan_ablation == "zero" and condition.get("memory") is not None:
        condition["memory"] = torch.zeros_like(condition["memory"])
        condition["plan"] = condition["memory"]
    elif plan_ablation == "reverse" and condition.get("memory") is not None:
        # Reverse features, not plan-vector order (attention is order invariant).
        condition["memory"] = condition["memory"].flip(-1)
        condition["plan"] = condition["memory"]
    hidden = model.initial_state(1, device)
    machine = scenario.initial_machine()
    reference_actions, reference_states = _reference_trajectory(scenario)
    records = []
    faults = 0
    forwards = 0
    error = ""
    diverged = False
    first_divergence = None
    first_fault = None
    rejoined = False
    prefix = 0
    started = time.perf_counter()
    while not machine.halted and machine.steps < max_steps:
        values, feedback = ncm_observation(machine)
        step = machine.steps
        if step < len(reference_states) and _same_state(machine.state_dict(), reference_states[step]):
            if diverged:
                rejoined = True
        elif not diverged:
            diverged = True
            first_divergence = step
        try:
            hidden, outputs = model.step(
                torch.from_numpy(values[None]).to(device),
                torch.from_numpy(feedback[None]).to(device), context, hidden, condition)
            forwards += 1
            action = decode(outputs, model.kind)
            target = action_target(action)
            reference_match = step < len(reference_actions) and np.array_equal(target, reference_actions[step])
            if reference_match and not diverged:
                prefix += 1
            elif not diverged:
                diverged = True
                first_divergence = step
            if capture:
                record = {"step": step, "pc": machine.pc, "predicted": action.to_dict(),
                          "reference_match": bool(reference_match)}
                if step < len(reference_actions):
                    from ncm.vm import Action
                    reference = scenario.program[reference_states[step]["pc"]]
                    record["reference"] = reference.to_dict()
                records.append(record)
            machine.step(action)
        except Exception as exc:
            faults += 1
            first_fault = machine.steps
            error = f"{type(exc).__name__}: {exc}"
            break
    if not machine.halted and not error:
        error = f"execution did not halt within {max_steps} actions"
    success = scenario.verify(machine)
    elapsed = time.perf_counter() - started
    return {
        "scenario_id": scenario.scenario_id, "components": scenario.components,
        "ood_group": scenario.ood_group, "success": bool(success),
        "completed": bool(machine.halted), "premature_termination": bool(machine.halted and not success),
        "steps": machine.steps, "forward_passes": forwards,
        "backbone_forward_passes_warm": 0, "task_cache_lookups": 0 if cache is None else 1,
        "invalid_actions": faults, "final_pc": machine.pc, "error": error,
        "elapsed_seconds": elapsed, "reference_steps": scenario.reference_steps,
        "instruction_efficiency": scenario.reference_steps / machine.steps if success and machine.steps else None,
        "first_reference_divergence_step": first_divergence,
        "first_execution_fault_step": first_fault,
        "reference_prefix_actions": prefix,
        "error_propagation_steps": machine.steps - first_divergence if first_divergence is not None else 0,
        "recovered_reference_state": bool(rejoined),
        "successful_alternative_path": bool(success and diverged),
        "recovered_after_unexpected_state": bool(success and diverged),
        **({"records": records} if capture else {}),
    }


def horizon_bin(steps: int) -> str:
    for upper, label in ((8, "01-08"), (24, "09-24"), (48, "25-48"), (96, "49-96")):
        if steps <= upper: return label
    return "97+"


def summarize(rows: list[dict]) -> dict:
    def mean(key, subset=None):
        selected = rows if subset is None else [r for r in rows if subset(r)]
        values = [r[key] for r in selected if r[key] is not None]
        return float(np.mean(values)) if values else None
    successful = [r for r in rows if r["success"]]
    groups = {}
    for group in sorted({r["ood_group"] for r in rows if r["ood_group"]}):
        subset = [r for r in rows if r["ood_group"] == group]
        groups[group] = {"scenarios": len(subset), "task_success": mean("success", lambda r: r in subset),
                         "mean_steps": mean("steps", lambda r: r in subset)}
    compositions = [r for r in rows if len(r["components"]) > 1]
    families = {}
    for family in sorted({"+".join(r["components"]) for r in rows}):
        subset = [r for r in rows if "+".join(r["components"]) == family]
        families[family] = {"scenarios": len(subset),
                            "task_success": mean("success", lambda r: r in subset),
                            "mean_steps": mean("steps", lambda r: r in subset)}
    horizons = {}
    for label in ("01-08", "09-24", "25-48", "49-96", "97+"):
        subset = [r for r in rows if horizon_bin(r["reference_steps"]) == label]
        if subset:
            horizons[label] = {"scenarios": len(subset), "task_success": mean("success", lambda r: r in subset),
                               "mean_reference_divergence": mean("first_reference_divergence_step", lambda r: r in subset)}
    return {
        "scenarios": len(rows), "task_success": mean("success"), "completion": mean("completed"),
        "composition_success": mean("success", lambda r: r in compositions),
        "invalid_action_rate": sum(r["invalid_actions"] for r in rows) / max(1, sum(r["forward_passes"] for r in rows)),
        "premature_termination_rate": mean("premature_termination"),
        "mean_steps": mean("steps"),
        "mean_actions_success": mean("steps", lambda r: r["success"]),
        "mean_instruction_efficiency_success": mean("instruction_efficiency"),
        "mean_forwards_completed": mean("forward_passes", lambda r: r["completed"]),
        "mean_rollout_ms": mean("elapsed_seconds") * 1000,
        "total_steps": sum(r["steps"] for r in rows),
        "first_divergence_mean": mean("first_reference_divergence_step"),
        "error_propagation_mean": mean("error_propagation_steps"),
        "recovered_reference_state_rate": mean("recovered_reference_state"),
        "successful_alternative_paths": sum(r["successful_alternative_path"] for r in rows),
        "recovered_after_unexpected_state": sum(r["recovered_after_unexpected_state"] for r in rows),
        "controller_forward_passes": sum(r["forward_passes"] for r in rows),
        "backbone_forward_passes_warm": 0,
        "task_cache_lookups": sum(r["task_cache_lookups"] for r in rows),
        "ood_groups": groups, "families": families, "success_by_execution_length": horizons,
    }


def accuracy_length_metrics(scenario_metrics: list[dict]) -> dict:
    result = {}
    for label in ("01-08", "09-24", "25-48", "49-96", "97+"):
        selected = [x for x in scenario_metrics if horizon_bin(x["reference_steps"]) == label]
        if selected:
            result[label] = {"scenarios": len(selected),
                             "action_accuracy": sum(x["exact"] for x in selected) / max(1, sum(x["steps"] for x in selected)),
                             "steps": sum(x["steps"] for x in selected)}
    for low, high in ((0, 7), (8, 23), (24, 47), (48, 95), (96, 255)):
        # Per-position accuracy is computed separately during detailed evaluation
        # when needed; horizon bins above are the primary length relationship.
        pass
    return result


@torch.no_grad()
def latency(model: ConditionedController, scenario: Scenario, cache: RepCache | None,
            device: str, repeats: int = 200) -> dict:
    values, feedback = ncm_observation(scenario.initial_machine())
    values_t = torch.from_numpy(values[None]).to(device)
    feedback_t = torch.from_numpy(feedback[None]).to(device)
    arrays = task_arrays(scenario, False)
    task = {name: torch.from_numpy(value[None]).to(device) for name, value in arrays.items()}
    reps = cache.batch([scenario.scenario_id], model.condition, device) if cache is not None else None
    context, condition = model.prepare_condition(task, reps, values_t)
    hidden = model.initial_state(1, device)
    for _ in range(20): hidden, _ = model.step(values_t, feedback_t, context, hidden, condition)
    if device == "mps": torch.mps.synchronize()
    started = time.perf_counter()
    for _ in range(repeats): hidden, _ = model.step(values_t, feedback_t, context, hidden, condition)
    if device == "mps": torch.mps.synchronize()
    elapsed = time.perf_counter() - started
    return {"device": device, "single_step_us": elapsed / repeats * 1e6,
            "steps_per_second": repeats / elapsed, "backbone_forwards": 0,
            "task_representation_source": "cache" if cache is not None else "structured ABI only"}


def evaluate(model: ConditionedController, data: str, representations: str,
             device: str = "cpu", splits=("val", "test", "ood"), limit: int = 0,
             details: bool = False) -> tuple[dict, dict]:
    result = {"condition": model.condition, "parameters": sum(p.numel() for p in model.parameters()),
              "inference_parameters": model.inference_parameters(), "splits": {}}
    failure_traces = {}
    for split in splits:
        scenarios = load_split(data, split)
        if limit: scenarios = scenarios[:limit]
        cache = RepCache(Path(representations) / f"{split}.pt") if model.condition != "scratch" else None
        items = prepare(scenarios, model.kind)
        metrics = action_accuracy(model, items, device, cache, by_scenario=True)
        scenario_metrics = metrics.pop("scenario_metrics")
        metrics["accuracy_by_execution_length"] = accuracy_length_metrics(scenario_metrics)
        rows = [rollout(model, s, cache, device, capture=details) for s in scenarios]
        result["splits"][split] = {"teacher_forced": metrics, "closed_loop": summarize(rows)}
        if details:
            result["splits"][split]["outcomes"] = [{k: v for k, v in r.items() if k != "records"} for r in rows]
            failures = [r for r in rows if not r["success"]]
            # Retain a bounded, diverse set of complete failure traces.
            selected = []
            seen = set()
            for row in failures:
                family = "+".join(row["components"])
                if family not in seen:
                    selected.append(row); seen.add(family)
                if len(selected) >= 24: break
            failure_traces[split] = selected
        print(model.condition, split, result["splits"][split]["closed_loop"], flush=True)
    val = load_split(data, "val")[0]
    val_cache = RepCache(Path(representations) / "val.pt") if model.condition != "scratch" else None
    result["inference"] = latency(model, val, val_cache, device)
    result["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    return result, failure_traces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="experiments/cross_representation_distillation/results/data")
    parser.add_argument("--representations", default="experiments/cross_representation_distillation/results/representations")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--splits", nargs="+", default=["val", "test", "ood"])
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model, checkpoint = load_conditioned(args.checkpoint, args.device)
    result, failures = evaluate(model, args.data, args.representations, args.device,
                                args.splits, args.limit, args.details)
    result["checkpoint_metadata"] = checkpoint["metadata"]
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    if args.details:
        Path(args.out).with_suffix(".failures.json").write_text(json.dumps(failures, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
