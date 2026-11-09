"""Construct/evaluate programmed and control controllers without training."""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import torch

from .data import load_scenarios
from .evaluate import evaluate, summarize
from .fields import encode, reference_fields
from .machine import RawSandbox
from .model import RawRecurrentController, construct_programmed, save


def deterministic(data):
    result = {"parameters": 0, "splits": {}}
    for split in ("val", "test", "ood"):
        rows = []; t0 = time.perf_counter()
        for s in load_scenarios(data, split):
            env = RawSandbox(s); fields = reference_fields(s)
            for f in fields:
                env.execute(encode(f))
                if env.halted: break
            rows.append({"success": env.verify_final(), "completed": env.halted,
                         "protocol_correct": env.verify_final(), "steps": len(fields), "correct_steps": len(fields),
                         "faults": 0, "ops": list(s.ops), "outcomes": list(s.outcomes),
                         "pc_start": s.pc_start, "pointer": s.pointer, "length": s.length})
        summary = summarize(rows); summary["runtime_seconds"] = time.perf_counter() - t0
        summary["us_per_scenario"] = summary["runtime_seconds"] / len(rows) * 1e6
        result["splits"][split] = {"closed_loop": summary}
    return result


def main():
    p = argparse.ArgumentParser(); p.add_argument("--root", default="experiments/weight_space/experiment_2")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = p.parse_args(); root = Path(a.root); data = root / "results/data"
    t0 = time.perf_counter(); model = construct_programmed().to(a.device).eval(); construction = time.perf_counter() - t0
    save(model, root / "checkpoints/programmed.pt", condition="programmed", optimizer="none")
    result = evaluate(model, data, a.device); result.update({"construction_seconds": construction,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        "programmed_states": len(model.programmed_states), "training_examples": 0})
    (root / "results/programmed.json").write_text(json.dumps(result, indent=2) + "\n")
    torch.manual_seed(0); random = RawRecurrentController().to(a.device).eval()
    save(random, root / "checkpoints/random_untrained.pt", condition="random")
    random_result = evaluate(random, data, a.device)
    (root / "results/random_untrained.json").write_text(json.dumps(random_result, indent=2) + "\n")
    det = deterministic(data); (root / "results/deterministic.json").write_text(json.dumps(det, indent=2) + "\n")
    print("programmed", {s: result["splits"][s]["closed_loop"]["task_success"] for s in result["splits"]})
    print("random", {s: random_result["splits"][s]["closed_loop"]["task_success"] for s in random_result["splits"]})
    print("deterministic", {s: det["splits"][s]["closed_loop"]["task_success"] for s in det["splits"]})


if __name__ == "__main__": main()
