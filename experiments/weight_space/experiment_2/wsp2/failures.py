"""Capture instruction-level failures without using them for training/selection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import load_scenarios
from .evaluate import rollout
from .model import load


def main():
    p = argparse.ArgumentParser(); p.add_argument("--root", default="experiments/weight_space/experiment_2")
    p.add_argument("--checkpoint", default="experiments/weight_space/experiment_2/checkpoints/baseline_seed0.pt")
    p.add_argument("--device", default="mps"); a = p.parse_args(); root = Path(a.root)
    model, _ = load(a.checkpoint, a.device); out = {"checkpoint": a.checkpoint, "selection": "first 12 failures in fixed OOD order", "failures": []}
    for s in load_scenarios(root / "results/data", "ood"):
        row = rollout(model, s, a.device, capture=True)
        if not row["success"]: out["failures"].append(row)
        if len(out["failures"]) >= 12: break
    (root / "results/failure_traces.json").write_text(json.dumps(out, indent=2) + "\n")
    print("captured", len(out["failures"]))


if __name__ == "__main__": main()
