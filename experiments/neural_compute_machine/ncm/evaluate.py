"""Closed-loop execution evaluation; semantic success is authoritative."""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
from unicorn.riscv_const import UC_RISCV_REG_PC

from reflex.riscv import HALT_INSTR, PROGRAM_START, Rv32i, pack, reg_const
from .model import Controller, decode, encode_rv, load_checkpoint
from .observations import (RV_OP_INDEX, ncm_observation, rv_observation,
                           task_arrays)
from .programs import Scenario, load_split
from .rv32 import identity_allocation
from .train import action_accuracy, prepare
from .vm import MAX_PC, VMFault


def _task_tensors(scenario: Scenario, kind: str, device: str):
    arrays = task_arrays(scenario, kind == "rv32")
    return {name: torch.from_numpy(value[None]).to(device) for name, value in arrays.items()}


@torch.no_grad()
def rollout(model: Controller, scenario: Scenario, device: str = "cpu",
            max_steps: int = MAX_PC, capture: bool = False) -> dict:
    model.eval()
    task = _task_tensors(scenario, model.kind, device)
    context = model.encode_task(task)
    hidden = model.initial_state(1, device)
    records = []
    faults = 0
    forwards = 0
    error = ""
    start = time.perf_counter()
    if model.kind == "rv32":
        allocation = identity_allocation()
        cpu = Rv32i()
        # Dynamic emit-and-execute, like original Reflex. Code is never observed.
        cpu.load_program(pack(*([HALT_INSTR] * MAX_PC)))
        for virtual, physical in allocation.items():
            cpu.uc.reg_write(reg_const(physical), scenario.initial_regs[virtual])
        cpu.uc.mem_write(0x5000, np.asarray(scenario.initial_memory, dtype=np.uint32).tobytes())
        halted = False; last_op = -1; steps = 0
        for _ in range(max_steps):
            values, feedback = rv_observation(cpu, last_op)
            try:
                hidden, outputs = model.step(
                    torch.from_numpy(values[None]).to(device),
                    torch.from_numpy(feedback[None]).to(device), context, hidden)
                forwards += 1
                fields = decode(outputs, model.kind)
                word = encode_rv(fields)
                pc = cpu.pc
                if capture:
                    records.append({"step": steps, "pc_action": (pc - PROGRAM_START) // 4,
                                    "predicted": fields.__dict__, "word": word})
                cpu.uc.mem_write(pc, int(word).to_bytes(4, "little"))
                cpu.uc.ctl_remove_cache(pc, pc + 4)
                cpu.step(); steps += 1; last_op = RV_OP_INDEX[fields.op]
                if fields.op == "JAL":
                    halted = True; break
            except Exception as exc:
                faults += 1; error = f"{type(exc).__name__}: {exc}"; break
        final_regs = {scenario.outputs[i]: cpu.reg(allocation[scenario.outputs[i]])
                      for i in range(len(scenario.components))}
        final_memory = np.frombuffer(cpu.mem_read(0x5000, 64 * 4), dtype="<u4")
        success = halted and all(u32(final_regs[r]) == u32(v) for r, v in scenario.expected_regs.items()) \
                  and all(u32(a) == u32(b) for a, b in zip(final_memory, scenario.expected_memory))
        pc_action = (cpu.pc - PROGRAM_START) // 4
    else:
        machine = scenario.initial_machine(); steps = 0
        for _ in range(max_steps):
            if machine.halted: break
            values, feedback = ncm_observation(machine)
            try:
                hidden, outputs = model.step(
                    torch.from_numpy(values[None]).to(device),
                    torch.from_numpy(feedback[None]).to(device), context, hidden)
                forwards += 1
                action = decode(outputs, model.kind)
                if capture:
                    records.append({"step": steps, "pc_action": machine.pc,
                                    "predicted": action.to_dict()})
                machine.step(action); steps += 1
            except Exception as exc:
                faults += 1; error = f"{type(exc).__name__}: {exc}"; break
        success = scenario.verify(machine)
        halted = machine.halted
        pc_action = machine.pc
    return {"scenario_id": scenario.scenario_id, "components": scenario.components,
            "ood_group": scenario.ood_group, "success": bool(success),
            "completed": bool(halted), "steps": steps, "forward_passes": forwards,
            "invalid_actions": faults, "final_pc": pc_action, "error": error,
            "elapsed_seconds": time.perf_counter() - start,
            "reference_steps": scenario.reference_steps,
            **({"records": records} if capture else {})}


# Imported late to keep the execution loop above readable.
from .vm import u32


def summarize(rows: list[dict]) -> dict:
    def mean(key, subset=None):
        selected = rows if subset is None else [r for r in rows if subset(r)]
        return float(np.mean([r[key] for r in selected])) if selected else None
    successful = [r for r in rows if r["success"]]
    total_steps = sum(r["steps"] for r in rows)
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
    return {"scenarios": len(rows), "task_success": mean("success"),
            "completion": mean("completed"),
            "composition_success": mean("success", lambda r: r in compositions),
            "invalid_action_rate": sum(r["invalid_actions"] for r in rows) / max(1, sum(r["forward_passes"] for r in rows)),
            "mean_steps": mean("steps"),
            "mean_actions_success": float(np.mean([r["steps"] for r in successful])) if successful else None,
            "mean_forwards_completed": mean("forward_passes", lambda r: r["completed"]),
            "mean_rollout_ms": float(np.mean([r["elapsed_seconds"] for r in rows]) * 1000),
            "total_steps": total_steps, "ood_groups": groups, "families": families}


@torch.no_grad()
def latency(model: Controller, scenario: Scenario, device: str, repeats: int = 200) -> dict:
    if model.kind == "rv32":
        cpu = Rv32i(); values, feedback = rv_observation(cpu)
    else:
        values, feedback = ncm_observation(scenario.initial_machine())
    values = torch.from_numpy(values[None]).to(device)
    feedback = torch.from_numpy(feedback[None]).to(device)
    task = _task_tensors(scenario, model.kind, device)
    context = model.encode_task(task); hidden = model.initial_state(1, device)
    for _ in range(20): hidden, _ = model.step(values, feedback, context, hidden)
    if device == "mps": torch.mps.synchronize()
    start = time.perf_counter()
    for _ in range(repeats): hidden, _ = model.step(values, feedback, context, hidden)
    if device == "mps": torch.mps.synchronize()
    elapsed = time.perf_counter() - start
    return {"device": device, "single_step_us": elapsed / repeats * 1e6,
            "steps_per_second": repeats / elapsed}


def evaluate(model: Controller, data: str, device: str = "cpu",
             splits=("val", "test", "ood"), limit: int = 0,
             details: bool = False) -> dict:
    result = {"kind": model.kind, "parameters": sum(p.numel() for p in model.parameters()),
              "splits": {}}
    for split in splits:
        scenarios = load_split(data, split)
        if limit: scenarios = scenarios[:limit]
        items = prepare(scenarios, model.kind)
        metrics = action_accuracy(model, items, device)
        rows = [rollout(model, s, device, capture=details) for s in scenarios]
        result["splits"][split] = {"teacher_forced": metrics, "closed_loop": summarize(rows)}
        if details: result["splits"][split]["rollouts"] = rows
        print(model.kind, split, result["splits"][split]["closed_loop"], flush=True)
    result["inference"] = latency(model, load_split(data, "val")[0], device)
    result["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    return result


def deterministic(data: str, out: str | None = None) -> dict:
    rows = []
    for split in ("val", "test", "ood"):
        for scenario in load_split(data, split):
            start = time.perf_counter(); machine = scenario.initial_machine()
            machine.run(list(scenario.program))
            rows.append({"split": split, "success": scenario.verify(machine),
                         "steps": machine.steps, "elapsed_seconds": time.perf_counter() - start})
    result = {"scenarios": len(rows), "task_success": float(np.mean([r["success"] for r in rows])),
              "mean_actions": float(np.mean([r["steps"] for r in rows])),
              "mean_complete_task_us": float(np.mean([r["elapsed_seconds"] for r in rows]) * 1e6)}
    if out: Path(out).write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--data", default="experiments/neural_compute_machine/results/data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--splits", nargs="+", default=["val", "test", "ood"])
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if args.deterministic:
        result = deterministic(args.data, args.out)
    else:
        model, checkpoint = load_checkpoint(args.checkpoint, args.device)
        result = evaluate(model, args.data, args.device, args.splits, args.limit, args.details)
        result["checkpoint_metadata"] = checkpoint["metadata"]
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
