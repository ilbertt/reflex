"""Static and closed-loop evaluation on held-out verified scenarios."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .actions import ACTIONS, SYSCALL_NUMBER
from .dataset import load_scenarios, load_split
from .features import extract_features
from .models import StructuredController, count_parameters, load_checkpoint
from .protocol import action_labels, reference_actions
from .sandbox import MAX_STEPS, Scenario, SyscallSandbox
from .train import action_metrics


def expected_syscall_numbers(s: Scenario) -> list[int]:
    nr = None
    result = []
    for name in reference_actions(s):
        if name.startswith("set_a7_"):
            nr = SYSCALL_NUMBER[name.removeprefix("set_a7_")]
        elif name == "ecall":
            result.append(nr)
    return result


@torch.no_grad()
def rollout(model: StructuredController, s: Scenario, device: str = "cpu",
            capture: bool = False) -> dict:
    env = SyscallSandbox(s)
    expected = reference_actions(s)
    records, correct, illegal = [], 0, 0
    predictions, logits_out, hidden_out = [], [], []
    error = ""
    for step in range(MAX_STEPS):
        if env.halted:
            break
        features = extract_features(env)
        x = torch.from_numpy(features[None]).to(device)
        try:
            logits, hidden = model(x, return_hidden=True)
            pred = int(logits.argmax(-1).item())
            word = env.execute(pred).word
        except Exception as exc:
            illegal += 1
            error = f"{type(exc).__name__}: {exc}"
            break
        if step < len(expected) and ACTIONS[pred].name == expected[step]:
            correct += 1
        if capture:
            records.append({"step": step, "pc": env.pc_slot, "expected": expected[step] if step < len(expected) else None,
                            "predicted": ACTIONS[pred].name, "word": word,
                            "logits": logits[0].cpu().numpy().tolist(), "hidden": hidden[0].cpu().numpy().tolist(),
                            "events": list(env.events)})
    actual_nrs = [int(e.split(":")[1]) for e in env.events if e.startswith("syscall:")]
    actual_nrs += [93 for e in env.events if e.startswith("exit:")]
    protocol_correct = actual_nrs == expected_syscall_numbers(s)
    success = env.verify_final()
    result = {"scenario_id": s.scenario_id, "op": s.op, "outcomes": list(s.outcomes),
              "success": success, "completed": env.halted, "steps": len(records) if capture else step + 1,
              "correct_steps": correct, "illegal": illegal, "exit_code": env.exit_code,
              "service_returns": env.service_returns, "events": env.events,
              "protocol_correct": protocol_correct, "error": error}
    if capture:
        result["records"] = records
    return result


def summarize_rollouts(rows: list[dict]) -> dict:
    n = len(rows)
    recovery = [r for r in rows if len(r["outcomes"]) > 1 and r["outcomes"][-1] == "success"]
    return {"scenarios": n, "task_success": float(np.mean([r["success"] for r in rows])),
            "completion": float(np.mean([r["completed"] for r in rows])),
            "protocol_correctness": float(np.mean([r["protocol_correct"] for r in rows])),
            "recovery_success": float(np.mean([r["success"] for r in recovery])) if recovery else None,
            "recovery_scenarios": len(recovery),
            "illegal_instruction_rate": float(sum(r["illegal"] for r in rows) / max(1, sum(r["steps"] for r in rows))),
            "mean_steps": float(np.mean([r["steps"] for r in rows])),
            "by_operation": {op: {"scenarios": sum(r["op"] == op for r in rows),
                                  "task_success": (float(np.mean([r["success"] for r in rows if r["op"] == op]))
                                                   if any(r["op"] == op for r in rows) else None)}
                             for op in ("read", "write", "close", "exit")}}


@torch.no_grad()
def benchmark_inference(model: StructuredController, data: dict[str, np.ndarray], device: str,
                        repeats: int = 100) -> dict:
    model.eval()
    result = {}
    for batch in (1, 256):
        x = torch.from_numpy(data["x"][:batch]).to(device)
        if len(x) < batch:
            x = x.repeat((batch + len(x) - 1) // len(x), 1)[:batch]
        for _ in range(10):
            model(x)
        if device == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeats):
            model(x)
        if device == "mps":
            torch.mps.synchronize()
        elapsed = time.perf_counter() - t0
        result[f"batch_{batch}_us_per_example"] = elapsed / repeats / batch * 1e6
        result[f"batch_{batch}_examples_per_second"] = repeats * batch / elapsed
    return result


def evaluate_model(model: StructuredController, data_dir: str | Path, device: str = "cpu",
                   splits: tuple[str, ...] = ("val", "test", "ood"), details: bool = False) -> dict:
    out = {"parameters": count_parameters(model), "splits": {}}
    for split in splits:
        static = action_metrics(model, load_split(data_dir, split), device)
        rows = [rollout(model, s, device, capture=details) for s in load_scenarios(data_dir, split)]
        out["splits"][split] = {"teacher_forced": static, "closed_loop": summarize_rollouts(rows)}
        if details:
            out["splits"][split]["rollouts"] = rows
    out["inference"] = benchmark_inference(model, load_split(data_dir, "val"), device)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", default="experiments/weight_space/results/data")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--details", action="store_true")
    args = p.parse_args()
    model, ckpt = load_checkpoint(args.checkpoint, args.device)
    result = evaluate_model(model, args.data, args.device, details=args.details)
    result["checkpoint"] = args.checkpoint
    result["checkpoint_metadata"] = ckpt["metadata"]
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
