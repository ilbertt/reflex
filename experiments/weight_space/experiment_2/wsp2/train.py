"""Supervised recurrent sequence training with identical data/update budgets."""
from __future__ import annotations

import argparse
import json
import random
import resource
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import load_scenarios, load_split
from .model import RawRecurrentController, construct_programmed, save


def sequences(data, limit=0):
    n = limit or int(data["scenario_index"].max()) + 1
    return [np.flatnonzero(data["scenario_index"] == i) for i in range(n)]


def batch_tensors(data, ids, device):
    max_t = max(len(i) for i in ids)
    x = np.zeros((len(ids), max_t, 60), dtype=np.float32)
    y = np.zeros((len(ids), max_t, 5), dtype=np.int64)
    mask = np.zeros((len(ids), max_t), dtype=np.bool_)
    for row, idx in enumerate(ids):
        n = len(idx); x[row, :n] = data["x"][idx]; y[row, :n] = data["y"][idx]; mask[row, :n] = True
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device), torch.from_numpy(mask).to(device)


def immediate_bits(y):
    # MPS in PyTorch 2.4 lacks integer right-shift; division is equivalent here.
    powers = torch.asarray([1 << i for i in range(12)], device=y.device)
    return ((y[..., 4] & 4095)[..., None] // powers) % 2


def loss_for(out, y, mask):
    losses = []
    for j in range(4):
        losses.append(F.cross_entropy(out[j].reshape(-1, out[j].shape[-1]),
                                      y[..., j].reshape(-1), reduction="none").reshape(y.shape[:2]))
    bits = immediate_bits(y)
    bit_loss = F.binary_cross_entropy_with_logits(out[4], bits.float(), reduction="none").mean(-1)
    losses.append(bit_loss)
    stacked = torch.stack(losses)
    return (stacked * mask).sum() / mask.sum() / len(losses)


@torch.no_grad()
def word_accuracy(model, data, ids, device):
    model.eval(); correct = total = 0
    for start in range(0, len(ids), 32):
        x, y, mask = batch_tensors(data, ids[start:start + 32], device)
        out, _ = model(x)
        op = out[0].argmax(-1); regs = [o.argmax(-1) for o in out[1:4]]; bits = out[4] > 0
        # Field-level exactness is equivalent to exact encoding for these fields.
        pred_bits = bits.to(y.dtype)
        true_bits = immediate_bits(y)
        field_ok = (op == y[..., 0])
        for j in range(3): field_ok &= regs[j] == y[..., j + 1]
        field_ok &= (pred_bits == true_bits).all(-1)
        correct += int((field_ok & mask).sum()); total += int(mask.sum())
    return correct / total


def train(condition, seed, data, out, history_path, metrics_path, epochs=100,
          batch=32, lr=0.003, device="mps", train_limit=0):
    t0 = time.perf_counter(); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    train_data = load_split(data, "train"); val = load_split(data, "val")
    train_ids = sequences(train_data, train_limit); val_ids = sequences(val)
    model = RawRecurrentController()
    if condition == "hybrid": construct_programmed(model)
    model.to(device); opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    history = [{"epoch": 0, "examples_consumed": 0, "updates": 0,
                "val_word_accuracy": word_accuracy(model, val, val_ids, device)}]
    updates = consumed = 0
    for epoch in range(1, epochs + 1):
        model.train(); order = np.random.default_rng(seed * 1000 + epoch).permutation(len(train_ids))
        total_loss = total_steps = 0
        for start in range(0, len(order), batch):
            ids = [train_ids[i] for i in order[start:start + batch]]
            x, y, mask = batch_tensors(train_data, ids, device)
            logits, _ = model(x); loss = loss_for(logits, y, mask)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            total_loss += float(loss.detach().cpu()) * int(mask.sum()); total_steps += int(mask.sum())
            updates += 1; consumed += int(mask.sum())
        va = word_accuracy(model, val, val_ids, device)
        history.append({"epoch": epoch, "examples_consumed": consumed, "updates": updates,
                        "train_loss": total_loss / total_steps, "val_word_accuracy": va})
        if epoch == 1 or epoch % 5 == 0: print(condition, seed, epoch, "loss", history[-1]["train_loss"], "val", va, flush=True)
    model.eval(); save(model, out, condition=condition, seed=seed, epochs=epochs, train_limit=train_limit)
    Path(history_path).write_text(json.dumps(history, indent=2) + "\n")
    metrics = {"condition": condition, "seed": seed, "train_scenarios": len(train_ids),
               "train_steps": sum(len(i) for i in train_ids), "epochs": epochs, "updates": updates,
               "examples_consumed": consumed, "runtime_seconds": time.perf_counter() - t0,
               "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
               "parameters": sum(p.numel() for p in model.parameters())}
    Path(metrics_path).write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


def main():
    p = argparse.ArgumentParser(); p.add_argument("--condition", choices=("baseline", "hybrid"), required=True)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--data", default="experiments/weight_space/experiment_2/results/data")
    p.add_argument("--out", required=True); p.add_argument("--history", required=True); p.add_argument("--metrics", required=True)
    p.add_argument("--epochs", type=int, default=100); p.add_argument("--batch", type=int, default=32); p.add_argument("--lr", type=float, default=.003)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu"); p.add_argument("--train-limit", type=int, default=0)
    a = p.parse_args(); train(a.condition, a.seed, a.data, a.out, a.history, a.metrics, a.epochs, a.batch, a.lr, a.device, a.train_limit)


if __name__ == "__main__": main()
