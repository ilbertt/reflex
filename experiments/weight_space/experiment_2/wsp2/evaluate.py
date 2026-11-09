"""Teacher-forced and closed-loop raw-state recurrent evaluation."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import load_scenarios, load_split
from .fields import encode, reference_fields
from .machine import MAX_STEPS, RawSandbox
from .model import decode, load
from .observations import observe
from .train import sequences, word_accuracy


def expected_nrs(s):
    from .fields import FIELD_OPS
    nr = None; out = []
    for f in reference_fields(s):
        if f.op == "addi" and f.rd == 17 and f.rs1 == 0: nr = f.imm
        if f.op == "ecall": out.append(nr)
    return out


@torch.no_grad()
def rollout(model, s, device="cpu", capture=False):
    env = RawSandbox(s); h = model.initial_state(1, device)
    expected = reference_fields(s); rows = []; correct = faults = taken = 0; error = ""
    for step in range(MAX_STEPS):
        if env.halted: break
        obs = observe(env)
        try:
            x = torch.from_numpy(obs[None]).to(device)
            h, out = model.step(x, h); pred = decode(out); word = encode(pred); pc = env.execute(word)
        except Exception as exc:
            faults += 1; error = f"{type(exc).__name__}: {exc}"; break
        taken += 1
        is_correct = step < len(expected) and pred == expected[step]
        correct += int(is_correct)
        if capture:
            rows.append({"step": step, "pc": pc, "observation": obs.tolist(),
                         "expected": expected[step].__dict__ if step < len(expected) else None,
                         "predicted": pred.__dict__, "word": word, "correct": is_correct,
                         "logits": [o[0].detach().cpu().numpy().tolist() for o in out],
                         "hidden": h[0].detach().cpu().numpy().tolist(), "events": list(env.events)})
    actual = [int(e.split(":")[1]) for e in env.events if e.startswith("syscall:")]
    actual += [93 for e in env.events if e.startswith("exit:")]
    return {"scenario_id": s.scenario_id, "split": s.split, "ops": list(s.ops), "outcomes": list(s.outcomes),
            "pc_start": s.pc_start, "pointer": s.pointer, "length": s.length,
            "success": env.verify_final(), "completed": env.halted, "steps": len(rows) if capture else taken,
            "correct_steps": correct, "faults": faults, "exit_code": env.exit_code,
            "returns": env.returns, "events": env.events, "protocol_correct": actual == expected_nrs(s),
            "error": error, **({"records": rows} if capture else {})}


def summarize(rows):
    def mean(key, subset=None):
        r = rows if subset is None else [x for x in rows if subset(x)]
        return float(np.mean([x[key] for x in r])) if r else None
    success = [r for r in rows if r["success"]]; failed = [r for r in rows if not r["success"]]
    recovery = [r for r in rows if len(r["outcomes"]) > 2 and r["outcomes"][-1] == "success"]
    return {"scenarios": len(rows), "task_success": mean("success"), "completion": mean("completed"),
            "protocol_correctness": mean("protocol_correct"), "recovery_success": mean("success", lambda r: r in recovery),
            "recovery_scenarios": len(recovery),
            "heldout_pair_success": mean("success", lambda r: tuple(r["ops"]) in (("write", "read"), ("read", "close"))),
            "execution_fault_rate": sum(r["faults"] for r in rows) / max(1, sum(r["steps"] for r in rows)),
            "mean_steps": mean("steps"), "mean_steps_success": float(np.mean([r["steps"] for r in success])) if success else None,
            "mean_steps_failure": float(np.mean([r["steps"] for r in failed])) if failed else None,
            "mean_correct_steps": mean("correct_steps")}


@torch.no_grad()
def latency(model, data, device):
    x = torch.from_numpy(data["x"][:1]).to(device); h = model.initial_state(1, device)
    for _ in range(20): h, _ = model.step(x, h)
    if device == "mps": torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(200): h, _ = model.step(x, h)
    if device == "mps": torch.mps.synchronize()
    return {"recurrent_step_us": (time.perf_counter() - t0) / 200 * 1e6}


def evaluate(model, data, device="cpu", splits=("val", "test", "ood"), details=False):
    out = {"parameters": sum(p.numel() for p in model.parameters()), "splits": {}}
    for split in splits:
        d = load_split(data, split); ids = sequences(d)
        rows = [rollout(model, s, device, details) for s in load_scenarios(data, split)]
        out["splits"][split] = {"teacher_forced_word_accuracy": word_accuracy(model, d, ids, device),
                                "closed_loop": summarize(rows)}
        if details: out["splits"][split]["rollouts"] = rows
    out["inference"] = latency(model, load_split(data, "val"), device)
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", default="experiments/weight_space/experiment_2/results/data"); p.add_argument("--out", required=True)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu"); p.add_argument("--details", action="store_true")
    a = p.parse_args(); model, ckpt = load(a.checkpoint, a.device)
    result = evaluate(model, a.data, a.device, details=a.details); result["checkpoint_metadata"] = ckpt["metadata"]
    Path(a.out).write_text(json.dumps(result, indent=2) + "\n"); print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
