"""Deterministic supervised training for baseline and programmed-initialization models."""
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

from .dataset import load_split
from .models import StructuredController, construct_programmed, count_parameters, save_checkpoint


def peak_rss_mb() -> float:
    # macOS reports bytes (Linux KiB); this experiment targets macOS.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)


def arrays_to_device(data: dict[str, np.ndarray], device: str):
    return (torch.from_numpy(data["x"]).to(device), torch.from_numpy(data["y"]).to(device))


@torch.no_grad()
def action_metrics(model: StructuredController, data: dict[str, np.ndarray], device: str, batch: int = 512) -> dict:
    model.eval()
    x, y = arrays_to_device(data, device)
    preds, losses = [], []
    for start in range(0, len(y), batch):
        xb, yb = x[start:start + batch], y[start:start + batch]
        logits = model(xb)
        losses.append(F.cross_entropy(logits, yb, reduction="sum"))
        preds.append(logits.argmax(-1))
    pred = torch.cat(preds)
    return {"accuracy": float((pred == y).float().mean().item()),
            "loss": float(torch.stack(losses).sum().item() / len(y)), "steps": len(y)}


def train(condition: str, seed: int, data: str | Path, out: str | Path,
          history_path: str | Path, epochs: int = 30, batch: int = 64,
          lr: float = 3e-3, device: str = "mps", train_limit: int = 0,
          exclude_partial: bool = False) -> dict:
    start_time = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train_data = load_split(data, "train")
    val_data = load_split(data, "val")
    if train_limit or exclude_partial:
        import json as _json
        scenarios = _json.loads((Path(data) / "scenarios.json").read_text())["train"]
        keep = []
        for i, owner in enumerate(train_data["scenario_index"]):
            s = scenarios[int(owner)]
            if exclude_partial and "partial" in s["outcomes"]:
                continue
            if train_limit and int(owner) >= train_limit:
                continue
            keep.append(i)
        train_data = {k: v[keep] for k, v in train_data.items()}
    x, y = arrays_to_device(train_data, device)
    model = StructuredController()
    if condition == "hybrid":
        construct_programmed(model)
    elif condition != "baseline":
        raise ValueError(condition)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    history = []
    init_val = action_metrics(model, val_data, device)
    history.append({"epoch": 0, "examples_consumed": 0, "updates": 0, "val": init_val})
    print(f"seed={seed} condition={condition} initial val acc={init_val['accuracy']:.4f}", flush=True)
    updates = 0
    consumed = 0
    for epoch in range(1, epochs + 1):
        model.train()
        # CPU generator makes permutation reproducible across MPS/CPU.
        generator = torch.Generator().manual_seed(seed * 1000 + epoch)
        order = torch.randperm(len(y), generator=generator).to(device)
        total_loss = 0.0
        for start in range(0, len(y), batch):
            idx = order[start:start + batch]
            xb, yb = x[idx], y[idx]
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(yb)
            updates += 1
            consumed += len(yb)
        val = action_metrics(model, val_data, device)
        row = {"epoch": epoch, "examples_consumed": consumed, "updates": updates,
               "train_loss": total_loss / len(y), "val": val}
        history.append(row)
        print(f"epoch={epoch:02d} loss={row['train_loss']:.5f} val={val['accuracy']:.4f}", flush=True)
    model.eval()
    save_checkpoint(model, out, condition=condition, seed=seed, epochs=epochs,
                    batch=batch, lr=lr, train_steps=len(y), exclude_partial=exclude_partial,
                    train_limit=train_limit)
    history_path = Path(history_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history, indent=2) + "\n")
    return {"condition": condition, "seed": seed, "parameters": count_parameters(model),
            "train_examples": len(y), "epochs": epochs, "updates": updates,
            "examples_consumed": consumed, "runtime_seconds": time.perf_counter() - start_time,
            "peak_rss_mb": peak_rss_mb(), "history": history}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", choices=("baseline", "hybrid"), required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", default="experiments/weight_space/results/data")
    p.add_argument("--out", required=True)
    p.add_argument("--history", dest="history_path", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--exclude-partial", action="store_true")
    args = p.parse_args()
    metrics = train(**vars(args))
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
