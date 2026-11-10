"""Experiment 5 scratch register controller on the added critical composition."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from crd.execution import rollout, summarize
from crd.model import load_conditioned
from .tasks import load_split


def run(data, out, device="cpu"):
    scenarios = [s.base for s in load_split(data, "critical")]
    runs = []
    for seed in (0, 1, 2):
        path = f"experiments/cross_representation_distillation/checkpoints/scratch_seed{seed}.pt"
        model, metadata = load_conditioned(path, device)
        rows = [rollout(model, scenario, None, device) for scenario in scenarios]
        runs.append({"seed": seed, "closed_loop": summarize(rows),
                     "outcomes": [{k: v for k, v in row.items() if k != "records"} for row in rows]})
    result = {"condition": "Experiment 5 scratch register attention", "runs": runs,
              "success_mean": float(np.mean([r["closed_loop"]["task_success"] for r in runs])),
              "success_std": float(np.std([r["closed_loop"]["task_success"] for r in runs], ddof=1))}
    Path(out).write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="experiments/neural_dataflow_execution/results/data")
    parser.add_argument("--out", default="experiments/neural_dataflow_execution/results/register_critical.json")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.out, args.device), indent=2))


if __name__ == "__main__": main()
