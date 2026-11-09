"""Bounded model-likelihood beam search with exact execution and final tests.

No reference action, reference PC map, or intermediate oracle is consulted. The
scenario verifier is applied only when a candidate emits HALT. This is purposely
a small search: two operation candidates and single-field alternatives per node.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import resource

import numpy as np
import torch
import torch.nn.functional as F

from .evaluate import rollout, summarize, _task_tensors
from .model import bits_value, decode, load_checkpoint
from .observations import action_target, ncm_observation
from .programs import load_split
from .vm import Action, Machine, OP_INDEX, OPS, VMFault


@dataclass
class Node:
    machine: Machine
    hidden: torch.Tensor
    log_probability: float
    records: list[dict]
    seen: set


def _bit_alternative(logits: torch.Tensor, bits: int) -> torch.Tensor:
    result = logits.clone()
    index = int(result.abs().argmin().item())
    result[index] = -result[index]
    return result


def _make_action(op_index: int, regs: list[int], const_logits, branch_logits) -> Action:
    op = OPS[op_index]; dst, src1, src2 = regs
    if op == "CONST": return Action(op, dst, imm=bits_value(const_logits, 12))
    if 1 <= op_index <= 9: return Action(op, dst, src1, src2)
    if op == "LOAD": return Action(op, dst, src1)
    if op == "STORE": return Action(op, src1=src1, src2=src2)
    if op == "BRANCH": return Action(op, src1=src1, imm=bits_value(branch_logits, 8))
    return Action("HALT")


def _active_fields(op_index: int):
    if op_index == 0: return ("dst", "const")
    if 1 <= op_index <= 9: return ("dst", "src1", "src2")
    if op_index == 10: return ("dst", "src1")
    if op_index == 11: return ("src1", "src2")
    if op_index == 12: return ("src1", "branch")
    return ()


def _log_probability(outputs, action: Action) -> float:
    op_index = OP_INDEX[action.op]
    score = float(F.log_softmax(outputs["op"][0], -1)[op_index].item())
    values = {"dst": action.dst, "src1": action.src1, "src2": action.src2}
    for name in ("dst", "src1", "src2"):
        if name in _active_fields(op_index):
            score += float(F.log_softmax(outputs[name][0], -1)[values[name]].item())
    for name, value, bits in (("const", action.imm & 0xfff, 12),
                              ("branch", action.imm & 0xff, 8)):
        if name in _active_fields(op_index):
            logits = outputs[name][0]
            target = torch.tensor([(value >> i) & 1 for i in range(bits)],
                                  device=logits.device, dtype=torch.float32)
            score += float(F.binary_cross_entropy_with_logits(
                logits, target, reduction="mean").neg().item())
    return score


def candidates(outputs) -> list[Action]:
    result = []
    op_top = outputs["op"][0].topk(min(2, outputs["op"].shape[-1])).indices.tolist()
    reg_top = {name: outputs[name][0].topk(min(2, outputs[name].shape[-1])).indices.tolist()
               for name in ("dst", "src1", "src2")}
    for op_index in op_top:
        regs = [reg_top[name][0] for name in ("dst", "src1", "src2")]
        const, branch = outputs["const"][0], outputs["branch"][0]
        base = _make_action(op_index, regs, const, branch)
        options = [base]
        active = _active_fields(op_index)
        for field_index, name in enumerate(("dst", "src1", "src2")):
            if name in active and len(reg_top[name]) > 1:
                alternate = regs.copy(); alternate[field_index] = reg_top[name][1]
                options.append(_make_action(op_index, alternate, const, branch))
        if "const" in active:
            options.append(_make_action(op_index, regs, _bit_alternative(const, 12), branch))
        if "branch" in active:
            options.append(_make_action(op_index, regs, const, _bit_alternative(branch, 8)))
        for action in options:
            if action not in result: result.append(action)
    return result


@torch.no_grad()
def search(model, scenario, device="cpu", beam_width=4, max_steps=128,
           max_forwards=512) -> dict:
    if model.kind == "rv32": raise ValueError("search prototype currently targets the NCM executor")
    model.eval()
    task = _task_tensors(scenario, model.kind, device)
    context = model.encode_task(task)
    machine = scenario.initial_machine()
    values, feedback = ncm_observation(machine)
    root = Node(machine, model.initial_state(1, device), 0.0, [],
                {(machine.pc, machine.regs.tobytes(), machine.memory.tobytes())})
    beam = [root]; forwards = executions = 0
    for depth in range(max_steps):
        next_nodes = []
        for node in beam:
            if forwards >= max_forwards: break
            values, feedback = ncm_observation(node.machine)
            hidden, outputs = model.step(torch.from_numpy(values[None]).to(device),
                                         torch.from_numpy(feedback[None]).to(device),
                                         context, node.hidden)
            forwards += 1
            for action in candidates(outputs):
                executions += 1
                machine = node.machine.clone()
                try:
                    machine.step(action)
                except VMFault:
                    continue
                values_next, feedback_next = ncm_observation(machine)
                record = {"values": values.tolist(), "feedback": feedback.tolist(),
                          "action": action_target(action).tolist()}
                records = node.records + [record]
                if machine.halted:
                    if scenario.verify(machine):
                        return {"success": True, "steps": machine.steps,
                                "forward_passes": forwards, "executions": executions,
                                "records": records, "log_probability": node.log_probability + _log_probability(outputs, action)}
                    continue  # A wrong HALT is not evidence about intermediate progress.
                state_key = (machine.pc, machine.regs.tobytes(), machine.memory.tobytes())
                if state_key in node.seen:
                    continue  # Exact non-progress loops only; changing loop state remains valid.
                next_nodes.append(Node(machine, hidden.clone(),
                                       node.log_probability + _log_probability(outputs, action),
                                       records, node.seen | {state_key}))
        if not next_nodes: break
        next_nodes.sort(key=lambda n: n.log_probability, reverse=True)
        beam = next_nodes[:beam_width]
    return {"success": False, "steps": max_steps, "forward_passes": forwards,
            "executions": executions, "records": []}


def run_search(checkpoint: str, data: str, out: str, device="cpu", split="ood",
               limit=32, beam_width=4, max_steps=128, max_forwards=512, group=""):
    model, ckpt = load_checkpoint(checkpoint, device)
    scenarios = load_split(data, split)
    if group: scenarios = [s for s in scenarios if s.ood_group == group]
    scenarios = scenarios[:limit]
    rows = []; distilled = []
    for i, scenario in enumerate(scenarios):
        model_only = rollout(model, scenario, device, max_steps=max_steps)
        found = search(model, scenario, device, beam_width, max_steps, max_forwards)
        row = {"scenario_id": scenario.scenario_id, "components": scenario.components,
               "ood_group": scenario.ood_group, "model_only_success": model_only["success"],
               "search_success": found["success"], "model_only_forwards": model_only["forward_passes"],
               "search_forwards": found["forward_passes"], "search_executions": found["executions"],
               "search_steps": found["steps"]}
        rows.append(row)
        if found["success"] and not model_only["success"]:
            distilled.append({"scenario": scenario.to_dict(), "records": found["records"]})
        print(i, row, flush=True)
    result = {"checkpoint": checkpoint, "split": split, "ood_group": group, "scenarios": len(rows),
              "model_only_success": float(np.mean([r["model_only_success"] for r in rows])),
              "search_success": float(np.mean([r["search_success"] for r in rows])),
              "additional_successes": sum(r["search_success"] and not r["model_only_success"] for r in rows),
              "mean_model_only_forwards": float(np.mean([r["model_only_forwards"] for r in rows])),
              "mean_search_forwards": float(np.mean([r["search_forwards"] for r in rows])),
              "mean_search_executions": float(np.mean([r["search_executions"] for r in rows])),
              "beam_width": beam_width, "max_steps": max_steps, "max_forwards": max_forwards,
              "verification": "task-specific final-state test only at HALT; no reference actions/intermediate score",
              "rows": rows}
    path = Path(out); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    path.with_suffix(".distill.json").write_text(json.dumps(distilled) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True); p.add_argument("--data", default="experiments/neural_compute_machine/results/data")
    p.add_argument("--out", required=True); p.add_argument("--device", default="cpu")
    p.add_argument("--split", default="ood"); p.add_argument("--limit", type=int, default=32)
    p.add_argument("--beam-width", type=int, default=4); p.add_argument("--max-steps", type=int, default=128)
    p.add_argument("--max-forwards", type=int, default=512)
    p.add_argument("--group", default="")
    args = p.parse_args()
    run_search(args.checkpoint, args.data, args.out, args.device, args.split,
               args.limit, args.beam_width, args.max_steps, args.max_forwards, args.group)


if __name__ == "__main__": main()
