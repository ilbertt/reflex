"""Measured CPU-vs-MPS small-controller benchmark (not an assumption about MPS)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ncm.programs import load_split
from .backbone import RepCache
from .execution import latency
from .model import load_conditioned
from .train import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="experiments/cross_representation_distillation")
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    root = Path(args.root)
    output = {}
    for condition in ("scratch", "token"):
        output[condition] = {}
        for device in ("cpu", "mps"):
            checkpoint = root / "checkpoints" / f"benchmark_{condition}_{device}.pt"
            training = train(condition, 0, str(root / "results" / "data"),
                             str(root / "results" / "representations"), str(checkpoint),
                             epochs=args.epochs, device=device, train_limit=72)
            model, _ = load_conditioned(checkpoint, device)
            cache = RepCache(root / "results" / "representations" / "val.pt") if condition != "scratch" else None
            inference = latency(model, load_split(root / "results" / "data", "val")[0], cache, device)
            output[condition][device] = {"training": training, "inference": inference}
            print(condition, device, json.dumps(output[condition][device]), flush=True)
    path = root / "results" / "device_benchmark.json"
    path.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__": main()
