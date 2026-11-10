"""VLA-inspired discrete structured action chunks with exact commit validation."""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

from .dataflow import (DFAction, DataflowMachine, OP_INDEX, VALUE_OPS, Value)
from .evaluate import summarize
from .model import DataflowController, decode, load_checkpoint
from .observations import observation, one_step, task_tensors
from .tasks import DataflowScenario, load_split, reference_trace


def forward_chunk_sequence(model: DataflowController, batch: dict[str, torch.Tensor],
                           task: dict[str, torch.Tensor], chunk_size: int):
    """Teacher-forced chunk loss with unknown in-chunk values masked.

    Reference execution supplies states, but any value produced earlier in the
    current chunk has its content and dependent-content features hidden. Memory
    is hidden after an in-chunk STORE. No future reference action is an input.
    """
    context = model.encode_task(task)
    hidden = model.initial_state(len(context), context.device)
    steps = []
    target_bits = None
    if model.immediate == "bitwise":
        raw = batch["targets"][..., 4]
        target_bits = torch.stack([torch.div(raw, 1 << i, rounding_mode="floor") & 1 for i in range(12)], dim=-1)
    for t in range(batch["contents"].shape[1]):
        obs = {name: batch[name][:, t] for name in (
            "contents", "ops", "dependencies", "dependency_handles", "dependency_contents",
            "metadata", "handles", "value_mask", "memory", "pc", "feedback")}
        position = t % chunk_size
        if position:
            chunk_start = t - position
            start_handle = batch["handles"][:, chunk_start].max(dim=1).values + 1
            new = batch["handles"][:, t] >= start_handle[:, None]
            obs["contents"] = obs["contents"].masked_fill(new, 0)
            new_dependency = obs["dependency_handles"] >= start_handle[:, None, None]
            obs["dependency_contents"] = obs["dependency_contents"].masked_fill(new_dependency, 0)
            previous_ops = batch["targets"][:, chunk_start:t, 0]
            stored = (previous_ops == OP_INDEX["STORE"]).any(dim=1)
            obs["memory"] = obs["memory"].masked_fill(stored[:, None], 0)
        hidden, out = model.step(
            obs, context, hidden, batch["targets"][:, t, 1], batch["targets"][:, t, 2],
            target_bits[:, t] if target_bits is not None else None)
        steps.append(out)
    return {name: torch.stack([step[name] for step in steps], dim=1) for name in steps[0]}


def speculate(machine: DataflowMachine, action: DFAction) -> DataflowMachine:
    """Append an unknown-content value without executing arithmetic/memory."""
    other = machine.clone()
    handles = (action.src1, action.src2, action.src3)
    for handle in handles:
        if handle in other.uses: other.uses[handle] += 1
    if action.op in VALUE_OPS:
        created = other._allocate()
        other.creation_counter += 1
        other.values[created] = Value(created, 0, action.op,
                                     tuple(h for h in handles if h in other.values),
                                     other.steps, other.creation_counter)
        other.uses[created] = 0
        other.defs[other.pc] = created
    if action.op == "STORE":
        other.memory = bytearray(len(other.memory))  # unknown, not predicted zero semantics
    other.last_op = OP_INDEX[action.op]
    other.steps += 1
    other.pc += 1
    return other


@torch.no_grad()
def generate_chunk(model: DataflowController, machine: DataflowMachine,
                   context: torch.Tensor, hidden: torch.Tensor, device: str,
                   chunk_size: int):
    actions = []
    hidden_states = []
    hypothetical = machine.clone()
    for _ in range(chunk_size):
        obs = observation(hypothetical)
        hidden, outputs = model.step(one_step(obs, device), context, hidden)
        action = decode(outputs, obs, model.kind, model.immediate)
        actions.append(action); hidden_states.append(hidden)
        hypothetical = speculate(hypothetical, action)
        # Control/memory outcomes must be observed before further open-loop commit.
        if action.op in ("BRANCH", "STORE", "HALT"): break
    return actions, hidden_states


@torch.no_grad()
def chunk_rollout(model: DataflowController, scenario: DataflowScenario,
                  chunk_size: int, commit_prefix: int, device="cpu", capture=False):
    context = model.encode_task(task_tensors(scenario, device))
    hidden = model.initial_state(1, device)
    machine = scenario.initial_machine()
    chunks = generated = generated_valid = valid_chunks = committed = 0
    early = {"branch": 0, "store": 0, "halt": 0}
    invalid = 0
    records = []
    generation_seconds = 0.0
    validation_seconds = 0.0
    started = time.perf_counter()
    error = ""
    while not machine.halted and machine.steps < 256:
        chunk_started = time.perf_counter()
        actions, hidden_states = generate_chunk(model, machine, context, hidden, device, chunk_size)
        generation_seconds += time.perf_counter() - chunk_started
        chunks += 1; generated += len(actions)
        # Score the complete generated chunk on an isolated exact clone, even
        # when receding-horizon execution commits only a shorter prefix.
        validation_started = time.perf_counter()
        validation = machine.clone()
        valid_count = 0
        for action in actions:
            try: validation.step(action); valid_count += 1
            except Exception: break
        generated_valid += valid_count
        valid_chunks += int(valid_count == len(actions))
        validation_seconds += time.perf_counter() - validation_started
        if actions and actions[-1].op == "BRANCH": early["branch"] += 1
        if actions and actions[-1].op == "STORE": early["store"] += 1
        if actions and actions[-1].op == "HALT": early["halt"] += 1
        used = 0
        for action in actions[:commit_prefix]:
            try:
                if capture:
                    records.append({"step": machine.steps, "pc": machine.pc,
                                    "predicted": action.to_dict(), "chunk": chunks,
                                    "generated_chunk_length": len(actions)})
                machine.step(action); used += 1
            except Exception as exc:
                invalid += 1; error = f"{type(exc).__name__}: {exc}"; break
        committed += used
        if used: hidden = hidden_states[used - 1]
        if invalid or not used: break
    if not machine.halted and not error:
        error = "execution did not halt within 256 actions"
    success = scenario.verify(machine)
    return {"scenario_id": scenario.scenario_id, "components": scenario.components,
            "ood_group": scenario.ood_group, "success": bool(success),
            "completed": bool(machine.halted), "premature_termination": bool(machine.halted and not success),
            "steps": machine.steps, "forward_passes": generated,
            "invalid_actions": invalid, "error": error, "first_divergence": None,
            "first_fault": machine.steps if invalid else None,
            "reference_steps": len(reference_trace(scenario)[0]),
            "original_register_reference_steps": scenario.reference_steps,
            "successful_alternative_path": False,
            "permuted_handles": False, "elapsed_seconds": time.perf_counter() - started,
            "diagnostic_validation_seconds": validation_seconds,
            "chunks": chunks, "generated_actions": generated,
            "committed_actions": committed, "chunk_calls": chunks,
            "chunk_validity": valid_chunks / max(1, chunks),
            "generated_action_validity": generated_valid / max(1, generated),
            "commit_prefix": commit_prefix, "chunk_size": chunk_size,
            "early_termination": early,
            "mean_chunk_generation_ms": generation_seconds / max(1, chunks) * 1000,
            **({"records": records} if capture else {})}


def evaluate_chunks(checkpoint: str, data: str, out: str, device="cpu",
                    split="test", limit=0, details=False):
    model, ckpt = load_checkpoint(checkpoint, device)
    scenarios = load_split(data, split)
    if limit: scenarios = scenarios[:limit]
    result = {"checkpoint": checkpoint, "metadata": ckpt["metadata"], "split": split,
              "conditions": {}}
    for chunk_size in (1, 2, 4, 8):
        for commit in ((1,) if chunk_size == 1 else (chunk_size, 1, 2)):
            if commit > chunk_size: continue
            name = f"chunk{chunk_size}_commit{commit}"
            rows = [chunk_rollout(model, s, chunk_size, commit, device, details) for s in scenarios]
            summary = summarize(rows)
            summary.update({
                "chunk_validity": float(np.mean([r["chunk_validity"] for r in rows])),
                "generated_action_validity": float(np.mean([r["generated_action_validity"] for r in rows])),
                "mean_generated_chunk_length": float(np.mean([r["generated_actions"] / max(1, r["chunks"]) for r in rows])),
                "chunk_calls": sum(r["chunk_calls"] for r in rows),
                "action_head_forward_passes": sum(r["forward_passes"] for r in rows),
                "mean_chunk_generation_ms": float(np.mean([r["mean_chunk_generation_ms"] for r in rows])),
                "mean_rollout_without_diagnostic_validation_ms": float(np.mean([
                    (r["elapsed_seconds"] - r["diagnostic_validation_seconds"]) * 1000 for r in rows])),
                "early_termination": {key: sum(r["early_termination"][key] for r in rows)
                                      for key in ("branch", "store", "halt")},
            })
            result["conditions"][name] = {"summary": summary,
                                          **({"outcomes": rows} if details else {})}
            print(name, summary, flush=True)
    result["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    Path(out).write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="experiments/neural_dataflow_execution/results/data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    evaluate_chunks(args.checkpoint, args.data, args.out, args.device, args.split,
                    args.limit, args.details)


if __name__ == "__main__": main()
