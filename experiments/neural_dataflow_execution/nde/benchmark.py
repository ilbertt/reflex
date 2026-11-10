"""Measured CPU/MPS choice and deterministic runtime cost."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
from pathlib import Path

import torch

from .evaluate import deterministic, latency
from .model import load_checkpoint
from .tasks import load_split
from .train import train


def run(out, root, run_training=True):
    result = {"environment": {"platform": platform.platform(), "python": platform.python_version(),
                              "torch": torch.__version__, "mps_available": torch.backends.mps.is_available(),
                              "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()},
              "deterministic": deterministic(root / "results/data")}
    if run_training:
        result["training"] = []
        for device in ("cpu", "mps"):
            metrics = train("df_pointer", 770, str(root / "results/data"),
                            str(root / f"checkpoints/benchmark_{device}.pt"), epochs=2,
                            device=device, train_limit=72)
            result["training"].append(metrics)
        scenario = load_split(root / "results/data", "val")[0]
        result["inference"] = []
        for device in ("cpu", "mps"):
            model, _ = load_checkpoint(root / "checkpoints/benchmark_cpu.pt", device)
            result["inference"].append(latency(model, scenario, device))
    Path(out).write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="experiments/neural_dataflow_execution")
    parser.add_argument("--out", default="experiments/neural_dataflow_execution/results/device_benchmark.json")
    parser.add_argument("--skip-training", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.out, Path(args.root), not args.skip_training), indent=2))


if __name__ == "__main__": main()
