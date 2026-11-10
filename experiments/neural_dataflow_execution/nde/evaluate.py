"""Closed-loop dataflow execution; functional outputs and memory are authoritative."""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

from .dataflow import DataflowMachine, MAX_ACTIONS
from .model import DataflowController, decode, load_checkpoint
from .observations import observation, one_step, task_tensors
from .tasks import DataflowScenario, load_split, reference_trace
from .train import action_accuracy, prepare


def _reference(scenario: DataflowScenario):
    records, _ = reference_trace(scenario)
    return [r["action"] for r in records], [r["observation"].state_dict() for r in records]


def same_semantic_action(predicted, reference) -> bool:
    """Compare only fields used by the operation, ignoring dummy pointers."""
    from .dataflow import BINARY
    if predicted.op != reference.op: return False
    op = reference.op
    if op == "CONST": return predicted.imm == reference.imm
    if op in BINARY: return (predicted.src1, predicted.src2) == (reference.src1, reference.src2)
    if op in ("LOAD", "PHI", "RETURN"): return predicted.src1 == reference.src1
    if op == "STORE": return (predicted.src1, predicted.src2) == (reference.src1, reference.src2)
    if op == "SELECT": return (predicted.src1, predicted.src2, predicted.src3) == (reference.src1, reference.src2, reference.src3)
    if op == "BRANCH": return (predicted.src1, predicted.imm) == (reference.src1, reference.imm)
    return True


def error_kind(predicted, reference) -> str | None:
    if reference is None or same_semantic_action(predicted, reference): return None
    if predicted.op == "HALT" and reference.op != "HALT": return "premature_termination"
    if predicted.op != reference.op: return "wrong_operation"
    if reference.op == "CONST": return "wrong_constant_value"
    if reference.op == "BRANCH" and predicted.imm != reference.imm: return "wrong_control_flow_target"
    if reference.op == "RETURN": return "wrong_return_value"
    return "wrong_value_identity"


def _permutation(scenario_id: str, step: int, n: int) -> list[int]:
    seed = int.from_bytes(hashlib.sha256(f"{scenario_id}:{step}".encode()).digest()[:8], "little")
    return np.random.default_rng(seed).permutation(n).tolist()


@torch.no_grad()
def rollout(model: DataflowController, scenario: DataflowScenario, device="cpu",
            max_steps=MAX_ACTIONS, capture=False, permute=False, relabel=False) -> dict:
    model.eval()
    task = task_tensors(scenario, device)
    context = model.encode_task(task)
    hidden = model.initial_state(1, device)
    machine = scenario.initial_machine()
    reference_actions, reference_states = _reference(scenario)
    records = []
    faults = forwards = 0
    first_divergence = None
    first_fault = None
    first_error_kind = None
    error = ""
    started = time.perf_counter()
    while not machine.halted and machine.steps < max_steps:
        step = machine.steps
        on_reference = step < len(reference_states) and machine.state_dict() == reference_states[step]
        if not on_reference and first_divergence is None: first_divergence = step
        if relabel:
            handles = list(machine.values)
            shuffled = _permutation(scenario.scenario_id, step, len(handles))
            machine = machine.relabelled(dict(zip(handles, shuffled)))
        order = _permutation(scenario.scenario_id, step, len(machine.values)) if permute else None
        obs = observation(machine, order)
        try:
            hidden, outputs = model.step(one_step(obs, device), context, hidden)
            forwards += 1
            action = decode(outputs, obs, model.kind, model.immediate)
            reference = reference_actions[step] if on_reference else None
            if reference is not None and not same_semantic_action(action, reference) and first_divergence is None:
                first_divergence = step
                first_error_kind = error_kind(action, reference)
            if capture:
                record = {"step": step, "pc": machine.pc, "predicted": action.to_dict(),
                          "on_reference_state": on_reference,
                          "reference": reference.to_dict() if reference else None,
                          "live_values": [{"handle": h, "content": machine.values[h].content,
                                           "creation_op": machine.values[h].creation_op,
                                           "dependencies": machine.values[h].dependencies}
                                          for h in machine.values]}
                records.append(record)
            created = machine.step(action)
            if capture and created is not None:
                records[-1]["created"] = machine.values[created].__dict__
        except Exception as exc:
            faults += 1; first_fault = machine.steps
            error = f"{type(exc).__name__}: {exc}"
            break
    if not machine.halted and not error:
        error = f"execution did not halt within {max_steps} actions"
    success = scenario.verify(machine)
    return {"scenario_id": scenario.scenario_id, "components": scenario.components,
            "ood_group": scenario.ood_group, "success": bool(success),
            "completed": bool(machine.halted), "premature_termination": bool(machine.halted and not success),
            "steps": machine.steps, "forward_passes": forwards,
            "invalid_actions": faults, "error": error,
            "first_divergence": first_divergence, "first_fault": first_fault,
            "first_error_kind": first_error_kind,
            "reference_steps": len(reference_actions),
            "original_register_reference_steps": scenario.reference_steps,
            "successful_alternative_path": bool(success and first_divergence is not None),
            "permuted_handles": permute, "relabeled_handles": relabel,
            "elapsed_seconds": time.perf_counter() - started,
            **({"records": records} if capture else {})}


def horizon_bin(steps: int) -> str:
    for upper, label in ((8, "01-08"), (24, "09-24"), (48, "25-48"),
                         (96, "49-96"), (192, "97-192")):
        if steps <= upper: return label
    return "193+"


def summarize(rows: list[dict]) -> dict:
    def mean(key, selected=None):
        selected = rows if selected is None else selected
        values = [r[key] for r in selected if r[key] is not None]
        return float(np.mean(values)) if values else None
    groups = {}
    for group in sorted({r["ood_group"] for r in rows if r["ood_group"]}):
        selected = [r for r in rows if r["ood_group"] == group]
        groups[group] = {"scenarios": len(selected), "task_success": mean("success", selected),
                         "successes": sum(r["success"] for r in selected)}
    families = {}
    for family in sorted({"+".join(r["components"]) for r in rows}):
        selected = [r for r in rows if "+".join(r["components"]) == family]
        families[family] = {"scenarios": len(selected), "task_success": mean("success", selected),
                            "successes": sum(r["success"] for r in selected)}
    horizons = {}
    for label in ("01-08", "09-24", "25-48", "49-96", "97-192", "193+"):
        selected = [r for r in rows if horizon_bin(r["reference_steps"]) == label]
        if selected:
            horizons[label] = {"scenarios": len(selected), "task_success": mean("success", selected),
                               "successes": sum(r["success"] for r in selected)}
    compositions = [r for r in rows if len(r["components"]) > 1]
    error_kinds = {kind: sum(r.get("first_error_kind") == kind for r in rows)
                   for kind in ("wrong_value_identity", "wrong_operation", "wrong_constant_value",
                                "wrong_control_flow_target", "wrong_return_value", "premature_termination")}
    return {"scenarios": len(rows), "task_success": mean("success"),
            "successes": sum(r["success"] for r in rows), "completion": mean("completed"),
            "composition_success": mean("success", compositions),
            "invalid_action_rate": sum(r["invalid_actions"] for r in rows) / max(1, sum(r["forward_passes"] for r in rows)),
            "premature_termination_rate": mean("premature_termination"),
            "mean_steps": mean("steps"), "mean_forwards": mean("forward_passes"),
            "mean_rollout_ms": mean("elapsed_seconds") * 1000,
            "first_divergence_mean": mean("first_divergence"),
            "successful_alternative_paths": sum(r["successful_alternative_path"] for r in rows),
            "first_error_decomposition": error_kinds,
            "ood_groups": groups, "families": families, "success_by_execution_length": horizons}


def quick_execution(model, scenarios, device):
    rows = [rollout(model, scenario, device) for scenario in scenarios]
    return {"scenarios": len(rows), "task_success": summarize(rows)["task_success"],
            "completion": summarize(rows)["completion"]}


@torch.no_grad()
def latency(model, scenario, device, repeats=100):
    obs = observation(scenario.initial_machine())
    tensor = one_step(obs, device)
    context = model.encode_task(task_tensors(scenario, device))
    hidden = model.initial_state(1, device)
    for _ in range(10): hidden, _ = model.step(tensor, context, hidden)
    if device == "mps": torch.mps.synchronize()
    started = time.perf_counter()
    for _ in range(repeats): hidden, _ = model.step(tensor, context, hidden)
    if device == "mps": torch.mps.synchronize()
    elapsed = time.perf_counter() - started
    return {"device": device, "single_step_us": elapsed / repeats * 1e6,
            "steps_per_second": repeats / elapsed}


def evaluate(model, data, device="cpu", splits=("val", "test", "ood", "critical"), limit=0,
             details=False, permutation_test=True):
    result = {"kind": model.kind, "parameters": sum(p.numel() for p in model.parameters()),
              "provenance": model.provenance, "immediate": model.immediate,
              "persistent": model.persistent, "splits": {}}
    for split in splits:
        scenarios = load_split(data, split)
        if limit: scenarios = scenarios[:limit]
        items = prepare(scenarios, model.kind)
        metrics = action_accuracy(model, items, device, by_scenario=True)
        scenario_metrics = metrics.pop("scenario_metrics")
        by_length = {}
        for row in scenario_metrics:
            label = horizon_bin(row["reference_steps"])
            value = by_length.setdefault(label, {"exact": 0, "steps": 0})
            value["exact"] += row["exact"]; value["steps"] += row["steps"]
        for value in by_length.values(): value["action_accuracy"] = value["exact"] / value["steps"]
        metrics["accuracy_by_execution_length"] = by_length
        rows = [rollout(model, s, device, capture=details) for s in scenarios]
        result["splits"][split] = {"teacher_forced": metrics, "closed_loop": summarize(rows)}
        if details:
            result["splits"][split]["outcomes"] = [{k: v for k, v in r.items() if k != "records"}
                                                   for r in rows]
            failures = [r for r in rows if not r["success"]]
            selected = []; seen = set()
            for row in failures:
                family = "+".join(row["components"])
                if family not in seen:
                    selected.append(row); seen.add(family)
                if len(selected) >= 24: break
            result["splits"][split]["failure_traces"] = selected
        if permutation_test and split in ("test", "ood"):
            permuted = [rollout(model, s, device, permute=True) for s in scenarios]
            result["splits"][split]["handle_permutation"] = summarize(permuted)
        print(model.kind, split, result["splits"][split]["closed_loop"], flush=True)
    result["inference"] = latency(model, load_split(data, "val")[0], device)
    result["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    return result


def deterministic(data, out=None):
    rows = []
    for split in ("val", "test", "ood", "critical"):
        for scenario in load_split(data, split):
            started = time.perf_counter()
            machine = scenario.program.run(scenario.initial_machine())
            rows.append({"success": scenario.verify(machine), "steps": machine.steps,
                         "elapsed_seconds": time.perf_counter() - started})
    result = {"scenarios": len(rows), "task_success": float(np.mean([r["success"] for r in rows])),
              "mean_actions": float(np.mean([r["steps"] for r in rows])),
              "mean_complete_task_us": float(np.mean([r["elapsed_seconds"] for r in rows])) * 1e6}
    if out: Path(out).write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--data", default="experiments/neural_dataflow_execution/results/data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--splits", nargs="+", default=["val", "test", "ood", "critical"])
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--no-permutation-test", action="store_true")
    args = parser.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if args.deterministic: result = deterministic(args.data, args.out)
    else:
        model, checkpoint = load_checkpoint(args.checkpoint, args.device)
        result = evaluate(model, args.data, args.device, tuple(args.splits), args.limit,
                          args.details, not args.no_permutation_test)
        result["checkpoint_metadata"] = checkpoint["metadata"]
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"kind": result.get("kind", "reference"),
                      "splits": {k: v["closed_loop"]["task_success"] for k, v in result.get("splits", {}).items()},
                      "peak_rss_mb": result.get("peak_rss_mb")}))


if __name__ == "__main__": main()
