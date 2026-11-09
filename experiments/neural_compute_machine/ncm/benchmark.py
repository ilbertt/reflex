"""Controlled small-workload CPU/MPS benchmark (training and inference)."""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import torch

from .evaluate import latency
from .model import Controller
from .programs import load_split
from .train import train


def main():
    p = argparse.ArgumentParser(); p.add_argument("--data", default="experiments/neural_compute_machine/results/data")
    p.add_argument("--out", default="experiments/neural_compute_machine/results/device_benchmark.json")
    p.add_argument("--epochs", type=int, default=2); args = p.parse_args()
    results = {"train_limit": 72, "epochs": args.epochs, "runs": []}
    scenario = load_split(args.data, "val")[0]
    with tempfile.TemporaryDirectory() as tmp:
        for device in ("cpu", "mps"):
            if device == "mps" and not torch.backends.mps.is_available(): continue
            metrics = train("ncm_attention", 0, args.data,
                            str(Path(tmp) / f"{device}.pt"), epochs=args.epochs,
                            train_limit=72, device=device)
            model = Controller("ncm_attention").to(device).eval()
            results["runs"].append({"device": device, "training": metrics,
                                    "inference": latency(model, scenario, device)})
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__": main()
