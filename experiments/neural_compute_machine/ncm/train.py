"""Supervised full-trajectory training with teacher-forced execution states."""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

from .model import Controller, exact_actions, field_masks, save_checkpoint, sequence_loss
from .observations import make_trace, task_arrays
from .programs import load_split


def prepare(scenarios, kind: str):
    return [(scenario, make_trace(scenario, kind),
             task_arrays(scenario, kind == "rv32")) for scenario in scenarios]


def batch(items, indices, device):
    selected = [items[i] for i in indices]
    length = max(item[1]["values"].shape[0] for item in selected)
    batch_size = len(selected)
    n_values = selected[0][1]["values"].shape[1]
    values = np.zeros((batch_size, length, n_values), dtype=np.int64)
    feedback = np.zeros((batch_size, length, 18), dtype=np.float32)
    targets = np.zeros((batch_size, length, 6), dtype=np.int64)
    mask = np.zeros((batch_size, length), dtype=np.bool_)
    for row, (_, trace, _) in enumerate(selected):
        n = trace["values"].shape[0]
        values[row, :n] = trace["values"]
        feedback[row, :n] = trace["feedback"]
        targets[row, :n] = trace["targets"]
        mask[row, :n] = True
    task = {name: np.stack([item[2][name] for item in selected])
            for name in selected[0][2]}
    def tensor(x): return torch.from_numpy(x).to(device)
    return tensor(values), tensor(feedback), {k: tensor(v) for k, v in task.items()}, tensor(targets), tensor(mask)


@torch.no_grad()
def action_accuracy(model, items, device, batch_size=32):
    model.eval(); exact = op_correct = total = 0
    fields = {name: [0, 0] for name in ("dst", "src1", "src2", "const", "branch")}
    for start in range(0, len(items), batch_size):
        ids = list(range(start, min(start + batch_size, len(items))))
        values, feedback, task, targets, mask = batch(items, ids, device)
        outputs = model.forward_sequence(values, feedback, task)
        e, o, n = exact_actions(outputs, targets, mask, model.kind)
        exact += e; op_correct += o; total += n
        masks = field_masks(targets[..., 0], model.kind)
        for name in fields:
            if name in ("dst", "src1", "src2"):
                j = {"dst": 1, "src1": 2, "src2": 3}[name]
                match = outputs[name].argmax(-1) == targets[..., j]
            else:
                j, bits = (4, 12) if name == "const" else (5, 8)
                target_bits = torch.stack([(torch.div(targets[..., j], 1 << i, rounding_mode="floor") % 2)
                                           for i in range(bits)], dim=-1)
                match = ((outputs[name] > 0) == target_bits.bool()).all(-1)
            active = mask & masks[name]
            fields[name][0] += int((match & active).sum()); fields[name][1] += int(active.sum())
    return {"action_accuracy": exact / max(total, 1),
            "operation_accuracy": op_correct / max(total, 1), "steps": total,
            "field_accuracy": {name: correct / count if count else None
                               for name, (correct, count) in fields.items()}}


def train(kind: str, seed: int, data: str, out: str, epochs: int = 50,
          batch_size: int = 16, lr: float = 0.001, device: str = "cpu",
          train_limit: int = 0, hidden: int = 96, recurrent: int = 128):
    torch.manual_seed(seed); np.random.seed(seed)
    start_time = time.perf_counter()
    scenarios = load_split(data, "train")
    if train_limit: scenarios = scenarios[:train_limit]
    val_scenarios = load_split(data, "val")
    items = prepare(scenarios, kind)
    val_items = prepare(val_scenarios, kind)
    model = Controller(kind, hidden, recurrent).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs * int(np.ceil(len(items) / batch_size))), eta_min=lr * 0.05)
    history = []
    consumed = updates = 0
    for epoch in range(epochs + 1):
        if epoch % 5 == 0 or epoch == epochs:
            metrics = action_accuracy(model, val_items, device)
            history.append({"epoch": epoch, **metrics, "updates": updates,
                            "examples_consumed": consumed,
                            "learning_rate": optimizer.param_groups[0]["lr"]})
            print(kind, "seed", seed, "limit", len(items), history[-1], flush=True)
        if epoch == epochs: break
        model.train()
        order = np.random.default_rng(seed * 10000 + epoch).permutation(len(items))
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size].tolist()
            values, feedback, task, targets, mask = batch(items, ids, device)
            outputs = model.forward_sequence(values, feedback, task)
            loss = sequence_loss(outputs, targets, mask, kind)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step()
            updates += 1; consumed += int(mask.sum())
        if device == "mps" and (epoch + 1) % 10 == 0:
            torch.mps.synchronize()
    model.eval()
    metadata = {"kind": kind, "seed": seed, "epochs": epochs, "batch_size": batch_size,
                "lr": lr, "train_limit": train_limit or len(items), "device": device,
                "hidden": hidden, "recurrent": recurrent}
    save_checkpoint(model, out, **metadata)
    runtime = time.perf_counter() - start_time
    metrics = {**metadata, "parameters": parameters, "updates": updates,
               "examples_consumed": consumed, "runtime_seconds": runtime,
               "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
               "final_validation": history[-1]}
    Path(out).with_suffix(".train.json").write_text(json.dumps(metrics, indent=2) + "\n")
    Path(out).with_suffix(".history.json").write_text(json.dumps(history, indent=2) + "\n")
    print("saved", out, json.dumps(metrics), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("ncm_attention", "ncm_categorical", "rv32"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", default="experiments/neural_compute_machine/results/data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--recurrent", type=int, default=128)
    args = parser.parse_args()
    train(args.kind, args.seed, args.data, args.out, args.epochs, args.batch,
          args.lr, args.device, args.train_limit, args.hidden, args.recurrent)


if __name__ == "__main__": main()
