"""Invoke the historical decoder on v18 prompts, preserving the original 40-row ceiling."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
from ..native_modality_v17.train import run
from .learn import CONTRACT


def launch(args):
    examples = json.loads(args.pairs.read_text())
    records, excluded, truncated = [], [], []
    for ex in examples:
        rows = ex["rows"]
        supported = len(rows) <= 40 and all(-16 <= x < 64 for row in rows for x in row[1:])
        if not supported:
            if ex["split"] == "train":
                excluded.append(ex["id"])
                continue
            # Only prefix diagnostics need a representable target. No reference is
            # given to the proposal path. Ignore these diagnostics in scoring.
            truncated.append(ex["id"])
            rows = [[13, 0, 0, 0]]
        records.append(dict(id=ex["id"], prompt=ex["request"], text=ex["source"],
                            split=ex["split"], rows=rows))
    args.out.mkdir(exist_ok=True, parents=True)
    run.save(args.out/"coverage.json", dict(excluded_train=excluded, unavailable_prefix=truncated))
    args.stage, args.local, args.batch, args.steps = "full", None, 8, 180
    with patch.object(run, "CONTRACT", CONTRACT), patch.object(run, "read", return_value=records):
        args.arms, args.alternatives = ["vocab", "structured"], 4
        run.run(args)
        if args.model == "coder":
            args.arms, args.alternatives = ["text"], 1
            run.run(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["small", "coder"], required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=18)
    launch(parser.parse_args())
