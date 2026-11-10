"""Experiment 5 operand-oracle diagnosis with explicit divergent-state limits.

Reference-state evaluation decodes every intervention on verified reference
states. Closed-loop evaluation executes actions from actual states. An oracle
is available only when the complete actual state (including step and PC) is the
verified reference state; no reference next action is used after divergence.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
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
from ncm.vm import Action, MAX_PC, OP_INDEX, OPS, VMFault
from crd.backbone import RepCache
from crd.execution import _same_state
from crd.model import ConditionedController, load_conditioned
from crd.train import make_batch

INTERVENTIONS = (
    "unmodified", "operation", "src1", "src2", "sources", "destination",
    "immediate", "control", "operands", "all_fields",
)


def reference_trajectory(scenario: Scenario) -> tuple[list[Action], list[dict]]:
    machine = scenario.initial_machine()
    actions: list[Action] = []
    states = [machine.state_dict()]
    while not machine.halted:
        action = scenario.program[machine.pc]
        actions.append(action)
        machine.step(action)
        states.append(machine.state_dict())
    return actions, states


def _operation(outputs: dict[str, torch.Tensor], op: str) -> None:
    outputs["op"] = torch.zeros_like(outputs["op"])
    outputs["op"][0, OP_INDEX[op]] = 1.0


def intervene(outputs: dict[str, torch.Tensor], reference: Action,
              intervention: str) -> Action:
    """Decode a prediction, replacing only the intervention's defined fields.

    Control injection corrects a wrong branch/non-branch decision and, for a
    reference branch, its condition and target. It does not correct arbitrary
    non-branch operation errors. Immediate injection covers CONST only.
    """
    if intervention not in INTERVENTIONS:
        raise ValueError(intervention)
    fields = {name: value for name, value in outputs.items() if name != "plan"}
    predicted_op = OPS[int(fields["op"][0].argmax(-1).item())]
    if intervention in ("operation", "all_fields"):
        _operation(fields, reference.op)
    if intervention == "control" and (predicted_op == "BRANCH" or reference.op == "BRANCH"):
        _operation(fields, reference.op)
    action = decode(fields, "ncm_attention")
    if intervention in ("src1", "sources", "operands", "all_fields"):
        action = replace(action, src1=reference.src1)
    if intervention in ("src2", "sources", "operands", "all_fields"):
        action = replace(action, src2=reference.src2)
    if intervention in ("destination", "operands", "all_fields"):
        action = replace(action, dst=reference.dst)
    if intervention in ("immediate", "operands", "all_fields") and action.op == "CONST":
        action = replace(action, imm=reference.imm if reference.op == "CONST" else 0)
    if intervention in ("control", "operands", "all_fields") and reference.op == "BRANCH":
        action = replace(action, src1=reference.src1, imm=reference.imm)
    return action


def mismatch_kind(predicted: Action, reference: Action, final_reference: bool = False) -> str:
    if predicted.op == "HALT" and not final_reference:
        return "premature_termination"
    if predicted.op != reference.op:
        if reference.op == "CONST" or predicted.op == "CONST":
            return "wrong_constant_value"
        if reference.op == "BRANCH" or predicted.op == "BRANCH":
            return "wrong_control_flow_target"
        return "wrong_operation"
    if reference.op == "CONST" and predicted.imm != reference.imm:
        # This ISA has one 12-bit encoding per value, so encoding and value
        # errors coincide. Keep separate counters and document the equivalence.
        return "wrong_constant_value"
    if reference.op == "BRANCH":
        if predicted.src1 != reference.src1:
            return "wrong_value_identity"
        if predicted.imm != reference.imm:
            return "wrong_control_flow_target"
    if predicted.src1 != reference.src1 or predicted.src2 != reference.src2:
        return "wrong_value_identity"
    if predicted.dst != reference.dst:
        return "wrong_register_destination"
    if predicted.imm != reference.imm:
        return "wrong_immediate_encoding"
    return "none"


def _counts() -> dict:
    return {"correct": 0, "steps": 0}


@torch.no_grad()
def reference_state_evaluation(model: ConditionedController, scenarios: list[Scenario],
                               cache: RepCache | None, device: str) -> dict:
    items = prepare(scenarios, "ncm_attention")
    result = {name: {"metrics": _counts(), "by_scenario": []} for name in INTERVENTIONS}
    confusion = {op: {predicted: 0 for predicted in OPS} for op in OPS}
    first_errors = {key: 0 for key in (
        "wrong_value_identity", "wrong_register_destination", "wrong_immediate_encoding",
        "wrong_constant_value", "wrong_control_flow_target", "wrong_operation",
        "premature_termination", "none")}
    field_confusion = {name: {"correct": 0, "wrong": 0} for name in
                       ("dst", "src1", "src2", "const", "branch")}
    first_mismatch_op_correct = 0
    first_mismatches = 0
    for start in range(0, len(items), 32):
        ids = list(range(start, min(start + 32, len(items))))
        values, feedback, task, targets, mask, reps, _, _ = make_batch(
            items, ids, device, cache, model.condition)
        outputs = model.forward_sequence(values, feedback, task, reps)
        for row, item in enumerate(items[start:start + len(ids)]):
            scenario = item[0]
            actions, _ = reference_trajectory(scenario)
            per_condition = {name: _counts() for name in INTERVENTIONS}
            first_seen = False
            for t, reference in enumerate(actions):
                one = {name: value[row, t:t + 1] for name, value in outputs.items()
                       if name != "plan" and value is not None}
                for intervention in INTERVENTIONS:
                    predicted = intervene(one, reference, intervention)
                    correct = np.array_equal(action_target(predicted), action_target(reference))
                    per_condition[intervention]["correct"] += int(correct)
                    per_condition[intervention]["steps"] += 1
                baseline = intervene(one, reference, "unmodified")
                confusion[reference.op][baseline.op] += 1
                for name in field_confusion:
                    if name == "dst": active = reference.op not in ("STORE", "BRANCH", "HALT")
                    elif name == "src1": active = reference.op not in ("CONST", "HALT")
                    elif name == "src2": active = reference.op in (
                        "ADD", "SUB", "AND", "OR", "XOR", "SHL", "SHR", "EQ", "LT", "STORE")
                    elif name == "const": active = reference.op == "CONST"
                    else: active = reference.op == "BRANCH"
                    if active:
                        attr = "imm" if name in ("const", "branch") else name
                        match = getattr(baseline, attr) == getattr(reference, attr)
                        field_confusion[name]["correct" if match else "wrong"] += 1
                if baseline != reference and not first_seen:
                    first_seen = True
                    first_mismatches += 1
                    first_mismatch_op_correct += int(baseline.op == reference.op)
                    kind = mismatch_kind(baseline, reference, t == len(actions) - 1)
                    first_errors[kind] += 1
            for intervention in INTERVENTIONS:
                result[intervention]["metrics"]["correct"] += per_condition[intervention]["correct"]
                result[intervention]["metrics"]["steps"] += per_condition[intervention]["steps"]
                result[intervention]["by_scenario"].append({
                    "scenario_id": scenario.scenario_id,
                    "reference_steps": scenario.reference_steps,
                    **per_condition[intervention],
                })
    for value in result.values():
        metrics = value.pop("metrics")
        value["action_accuracy"] = metrics["correct"] / max(1, metrics["steps"])
        value.update(metrics)
    return {"interventions": result, "baseline_operation_confusion": confusion,
            "baseline_field_confusion": field_confusion,
            "baseline_first_mismatch": {
                "count": first_mismatches, "operation_correct": first_mismatch_op_correct,
                "operation_correct_rate": first_mismatch_op_correct / max(1, first_mismatches),
                "error_decomposition": first_errors,
            }}


def _task_context(model: ConditionedController, scenario: Scenario,
                  cache: RepCache | None, device: str):
    arrays = task_arrays(scenario, False)
    task = {name: torch.from_numpy(value[None]).to(device) for name, value in arrays.items()}
    initial_values, _ = ncm_observation(scenario.initial_machine())
    initial_tensor = torch.from_numpy(initial_values[None]).to(device)
    reps = cache.batch([scenario.scenario_id], model.condition, device) if cache is not None else None
    return model.prepare_condition(task, reps, initial_tensor)


@torch.no_grad()
def closed_loop(model: ConditionedController, scenario: Scenario, cache: RepCache | None,
                intervention: str, device: str = "cpu", capture: bool = False) -> dict:
    context, condition = _task_context(model, scenario, cache, device)
    hidden = model.initial_state(1, device)
    machine = scenario.initial_machine()
    reference_actions, reference_states = reference_trajectory(scenario)
    records = []
    first_divergence = None
    first_fault = None
    error = ""
    faults = forwards = oracle_available = oracle_applied = 0
    started = time.perf_counter()
    while not machine.halted and machine.steps < MAX_PC:
        step = machine.steps
        on_reference = step < len(reference_states) and _same_state(
            machine.state_dict(), reference_states[step])
        if not on_reference and first_divergence is None:
            first_divergence = step
        values, feedback = ncm_observation(machine)
        try:
            hidden, outputs = model.step(
                torch.from_numpy(values[None]).to(device),
                torch.from_numpy(feedback[None]).to(device), context, hidden, condition)
            forwards += 1
            if on_reference:
                reference = reference_actions[step]
                oracle_available += 1
                predicted = intervene(outputs, reference, intervention)
                oracle_applied += int(intervention != "unmodified")
            else:
                predicted = decode(outputs, model.kind)
                reference = None
            if capture:
                records.append({"step": step, "pc": machine.pc,
                                "on_reference_state": on_reference,
                                "predicted": predicted.to_dict(),
                                "reference": reference.to_dict() if reference else None})
            machine.step(predicted)
        except Exception as exc:
            faults += 1
            first_fault = machine.steps
            error = f"{type(exc).__name__}: {exc}"
            break
    if not machine.halted and not error:
        error = f"execution did not halt within {MAX_PC} actions"
    success = scenario.verify(machine)
    return {"scenario_id": scenario.scenario_id, "components": scenario.components,
            "ood_group": scenario.ood_group, "reference_steps": scenario.reference_steps,
            "success": bool(success), "completed": bool(machine.halted),
            "premature_termination": bool(machine.halted and not success),
            "steps": machine.steps, "forward_passes": forwards,
            "invalid_actions": faults, "first_divergence": first_divergence,
            "first_fault": first_fault, "error": error,
            "oracle_available_steps": oracle_available,
            "oracle_applied_steps": oracle_applied,
            "post_divergence_steps_without_oracle": max(0, forwards - oracle_available),
            "elapsed_seconds": time.perf_counter() - started,
            **({"records": records} if capture else {})}


def summarize(rows: list[dict]) -> dict:
    def mean(key: str, selected=rows):
        values = [r[key] for r in selected if r[key] is not None]
        return float(np.mean(values)) if values else None
    horizons = {}
    for low, high, label in ((1, 8, "01-08"), (9, 24, "09-24"),
                             (25, 48, "25-48"), (49, 96, "49-96"), (97, 256, "97+")):
        selected = [r for r in rows if low <= r["reference_steps"] <= high]
        if selected:
            horizons[label] = {"scenarios": len(selected), "success": mean("success", selected),
                               "successes": sum(r["success"] for r in selected)}
    groups = {}
    for group in sorted({r["ood_group"] for r in rows if r["ood_group"]}):
        selected = [r for r in rows if r["ood_group"] == group]
        groups[group] = {"scenarios": len(selected), "success": mean("success", selected),
                         "successes": sum(r["success"] for r in selected)}
    return {"scenarios": len(rows), "success": mean("success"),
            "successes": sum(r["success"] for r in rows),
            "completion": mean("completed"),
            "premature_termination": mean("premature_termination"),
            "invalid_action_rate": sum(r["invalid_actions"] for r in rows) / max(1, sum(r["forward_passes"] for r in rows)),
            "mean_steps": mean("steps"), "first_divergence_mean": mean("first_divergence"),
            "oracle_available_fraction": sum(r["oracle_available_steps"] for r in rows) / max(1, sum(r["forward_passes"] for r in rows)),
            "post_divergence_steps_without_oracle": sum(r["post_divergence_steps_without_oracle"] for r in rows),
            "mean_rollout_ms": mean("elapsed_seconds") * 1000,
            "success_by_reference_length": horizons, "ood_groups": groups}


def run(checkpoints: list[str], data: str, representations: str, out: str,
        device: str = "cpu", splits: tuple[str, ...] = ("test", "ood"), limit: int = 0):
    started = time.perf_counter()
    result = {"methodology": {
        "reference_state": "Every prediction starts from a verified reference state and reference-trained hidden trajectory; selected decoded fields are replaced.",
        "closed_loop": "Actions execute and hidden/machine state continue from actual state. Oracle fields are supplied only on exact full reference states. After divergence no reference action is used.",
        "control": "Corrects branch/non-branch decisions; on reference BRANCH also injects condition and target.",
        "divergent_state_oracle": "undefined and not applied",
        "interventions": list(INTERVENTIONS),
    }, "runs": []}
    for checkpoint in checkpoints:
        model, ckpt = load_conditioned(checkpoint, device)
        cache_condition = model.condition != "scratch"
        run_result = {"checkpoint": checkpoint, "checkpoint_metadata": ckpt["metadata"],
                      "condition": model.condition, "splits": {}}
        for split in splits:
            scenarios = load_split(data, split)
            if limit: scenarios = scenarios[:limit]
            cache = RepCache(Path(representations) / f"{split}.pt") if cache_condition else None
            print(checkpoint, split, "reference-state", flush=True)
            reference = reference_state_evaluation(model, scenarios, cache, device)
            closed = {}
            traces = {}
            for intervention in INTERVENTIONS:
                print(checkpoint, split, intervention, flush=True)
                rows = [closed_loop(model, scenario, cache, intervention, device,
                                    capture=intervention == "unmodified") for scenario in scenarios]
                closed[intervention] = summarize(rows)
                if intervention == "unmodified":
                    traces = rows
            run_result["splits"][split] = {"reference_state": reference, "closed_loop": closed}
            trace_path = Path(out).with_name(
                f"{Path(out).stem}_{model.condition}_seed{ckpt['metadata']['seed']}_{split}_traces.json")
            trace_path.write_text(json.dumps(traces, indent=2) + "\n")
        run_result["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
        result["runs"].append(run_result)
        Path(out).write_text(json.dumps(result, indent=2) + "\n")
    result["runtime_seconds"] = time.perf_counter() - started
    result["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    Path(out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"runtime_seconds": result["runtime_seconds"],
                      "peak_rss_mb": result["peak_rss_mb"], "runs": len(result["runs"])}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--data", default="experiments/cross_representation_distillation/results/data")
    parser.add_argument("--representations", default="experiments/cross_representation_distillation/results/representations")
    parser.add_argument("--out", default="experiments/neural_dataflow_execution/results/oracle_interventions.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--splits", nargs="+", default=["test", "ood"])
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    run(args.checkpoints, args.data, args.representations, args.out, args.device,
        tuple(args.splits), args.limit)


if __name__ == "__main__":
    main()
