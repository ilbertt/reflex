"""Construct and verify the no-gradient weight-programmed controller."""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import torch

from .evaluate import evaluate_model
from .models import construct_programmed, count_parameters, save_checkpoint
from .protocol import programming_rules


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="experiments/weight_space/checkpoints/programmed.pt")
    p.add_argument("--data", default="experiments/weight_space/results/data")
    p.add_argument("--metrics", default="experiments/weight_space/results/programmed.json")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()
    t0 = time.perf_counter()
    model = construct_programmed().to(args.device).eval()
    construction_seconds = time.perf_counter() - t0
    save_checkpoint(model, args.out, condition="programmed", optimizer="none",
                    rules=len(programming_rules()), construction_seconds=construction_seconds)
    result = evaluate_model(model, args.data, args.device)
    result.update({"construction_seconds": construction_seconds,
                   "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
                   "programmed_rules": len(programming_rules()), "training_examples": 0})
    Path(args.metrics).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
