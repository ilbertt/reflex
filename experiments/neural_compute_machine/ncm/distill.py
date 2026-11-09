"""Fine-tune on additional successful search trajectories plus replay data."""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

from .model import load_checkpoint, save_checkpoint, sequence_loss
from .observations import task_arrays
from .programs import Scenario, load_split
from .train import batch, prepare


def load_searched(path: str):
    payload = json.loads(Path(path).read_text())
    items = []
    for entry in payload:
        scenario = Scenario.from_dict(entry["scenario"])
        records = entry["records"]
        trace = {"values": np.asarray([r["values"] for r in records], dtype=np.int64),
                 "feedback": np.asarray([r["feedback"] for r in records], dtype=np.float32),
                 "targets": np.asarray([r["action"] for r in records], dtype=np.int64)}
        items.append((scenario, trace, task_arrays(scenario)))
    return items


def distill(checkpoint: str, searched: str, data: str, out: str,
            device="cpu", epochs=5, replay=256, lr=1e-4, batch_size=16):
    model, base = load_checkpoint(checkpoint, device)
    found = load_searched(searched)
    if not found:
        raise ValueError("no additional successful search trajectories to distill")
    replay_items = prepare(load_split(data, "train")[:replay], model.kind)
    items = replay_items + found
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    consumed = updates = 0; start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        order = np.random.default_rng(7100 + epoch).permutation(len(items))
        for start_index in range(0, len(order), batch_size):
            values, feedback, task, targets, mask = batch(items, order[start_index:start_index + batch_size].tolist(), device)
            outputs = model.forward_sequence(values, feedback, task)
            loss = sequence_loss(outputs, targets, mask, model.kind)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); updates += 1; consumed += int(mask.sum())
    model.eval()
    metadata = {**base["metadata"], "distilled": True, "distill_epochs": epochs,
                "search_trajectories": len(found), "replay_scenarios": replay}
    save_checkpoint(model, out, **metadata)
    metrics = {**metadata, "updates": updates, "examples_consumed": consumed,
               "runtime_seconds": time.perf_counter() - start,
               "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2}
    Path(out).with_suffix(".train.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main():
    p = argparse.ArgumentParser(); p.add_argument("--checkpoint", required=True)
    p.add_argument("--searched", required=True); p.add_argument("--data", default="experiments/neural_compute_machine/results/data")
    p.add_argument("--out", required=True); p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=5); p.add_argument("--replay", type=int, default=256)
    args = p.parse_args()
    print(json.dumps(distill(args.checkpoint, args.searched, args.data, args.out,
                             args.device, args.epochs, args.replay), indent=2))


if __name__ == "__main__": main()
