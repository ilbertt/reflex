"""Closed-loop arbitrary value-identity relabeling robustness."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluate import rollout, summarize
from .model import load_checkpoint
from .tasks import load_split


def run(data, out, device="cpu"):
    result = {"method": "Dense random bijection of every actual value handle before every action; contents, definitions, dependencies, memory, and allocation order are preserved.",
              "runs": []}
    for kind in ("df_pointer", "df_categorical"):
        for seed in (0, 1, 2):
            checkpoint = f"experiments/neural_dataflow_execution/checkpoints/{kind}_seed{seed}.pt"
            model, _ = load_checkpoint(checkpoint, device)
            entry = {"kind": kind, "seed": seed, "splits": {}}
            for split in ("test", "ood"):
                rows = [rollout(model, scenario, device, relabel=True)
                        for scenario in load_split(data, split)]
                entry["splits"][split] = summarize(rows)
                print(kind, seed, split, entry["splits"][split]["task_success"], flush=True)
            result["runs"].append(entry)
    Path(out).write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="experiments/neural_dataflow_execution/results/data")
    parser.add_argument("--out", default="experiments/neural_dataflow_execution/results/handle_relabeling.json")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run(args.data, args.out, args.device)


if __name__ == "__main__": main()
