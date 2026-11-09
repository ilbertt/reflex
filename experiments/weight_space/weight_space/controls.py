"""Negative neural control and deterministic reference implementation."""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

from .actions import ACTION_INDEX
from .dataset import load_scenarios, load_split
from .evaluate import evaluate_model, summarize_rollouts
from .models import StructuredController, save_checkpoint
from .protocol import reference_actions
from .sandbox import SyscallSandbox
from .train import action_metrics


def deterministic(data, splits=("val", "test", "ood")):
    result = {"parameters": 0, "training_examples": 0, "splits": {}}
    for split in splits:
        rows = []
        t0 = time.perf_counter()
        for s in load_scenarios(data, split):
            env = SyscallSandbox(s)
            actions = reference_actions(s)
            for name in actions:
                env.execute(ACTION_INDEX[name])
                if env.halted:
                    break
            rows.append({"success": env.verify_final(), "completed": env.halted,
                         "protocol_correct": env.verify_final(), "illegal": 0,
                         "steps": len(actions), "op": s.op, "outcomes": list(s.outcomes)})
        elapsed = time.perf_counter() - t0
        summary = summarize_rollouts(rows)
        summary["runtime_seconds"] = elapsed
        summary["us_per_scenario"] = elapsed / len(rows) * 1e6
        result["splits"][split] = {"closed_loop": summary}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="experiments/weight_space/results/data")
    p.add_argument("--out-dir", default="experiments/weight_space/results")
    p.add_argument("--ckpt", default="experiments/weight_space/checkpoints/random_untrained.pt")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()
    torch.manual_seed(0)
    model = StructuredController().to(args.device).eval()
    save_checkpoint(model, args.ckpt, condition="random_untrained", seed=0)
    random_result = evaluate_model(model, args.data, args.device)
    random_result["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    det = deterministic(args.data)
    out = Path(args.out_dir)
    (out / "random_untrained.json").write_text(json.dumps(random_result, indent=2) + "\n")
    (out / "deterministic.json").write_text(json.dumps(det, indent=2) + "\n")
    print("random OOD", random_result["splits"]["ood"]["closed_loop"])
    print("deterministic OOD", det["splits"]["ood"]["closed_loop"])


if __name__ == "__main__":
    main()
