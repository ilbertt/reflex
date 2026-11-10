"""Supervised training on verified dataflow execution trajectories."""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

from .model import (DataflowController, prediction_matches, save_checkpoint,
                    sequence_loss)
from .observations import batch, field_masks, prepare
from .tasks import load_split


@torch.no_grad()
def action_accuracy(model: DataflowController, items, device="cpu", batch_size=32,
                    by_scenario=False) -> dict:
    model.eval()
    exact = op_correct = total = 0
    fields = {name: [0, 0] for name in ("src1", "src2", "src3", "const", "branch")}
    scenario_metrics = []
    for start in range(0, len(items), batch_size):
        ids = list(range(start, min(start + batch_size, len(items))))
        selected = [items[i] for i in ids]
        packed = batch(items, ids, device)
        task = {}
        from ncm.observations import task_arrays
        for name, value in task_arrays(selected[0].scenario.base, False).items():
            task[name] = torch.from_numpy(np.stack([
                task_arrays(item.scenario.base, False)[name] for item in selected])).to(device)
        outputs = model.forward_sequence(packed, task)
        exact_match, matches = prediction_matches(outputs, packed["targets"], model.immediate)
        mask = packed["mask"]
        exact += int((exact_match & mask).sum()); total += int(mask.sum())
        op_correct += int((matches["op"] & mask).sum())
        masks = field_masks(packed["targets"][..., 0])
        for name in fields:
            active = mask & masks[name]
            fields[name][0] += int((matches[name] & active).sum())
            fields[name][1] += int(active.sum())
        if by_scenario:
            for row, item in enumerate(selected):
                scenario_metrics.append({
                    "scenario_id": item.scenario.scenario_id,
                    "reference_steps": len(item.observations),
                    "exact": int((exact_match[row] & mask[row]).sum()),
                    "steps": int(mask[row].sum()),
                })
    result = {"action_accuracy": exact / max(1, total),
              "operation_accuracy": op_correct / max(1, total), "steps": total,
              "field_accuracy": {name: correct / count if count else None
                                 for name, (correct, count) in fields.items()}}
    if by_scenario: result["scenario_metrics"] = scenario_metrics
    return result


def train(kind: str, seed: int, data: str, out: str, epochs: int = 35,
          batch_size: int = 16, lr: float = 0.001, device: str = "cpu",
          train_limit: int = 0, hidden: int = 96, recurrent: int = 128,
          provenance: bool = True, immediate: str = "compositional",
          persistent: bool = True, curriculum: bool = True,
          decoder: str = "autoregressive", chunk_size: int = 8):
    torch.manual_seed(seed); np.random.seed(seed)
    started = time.perf_counter()
    scenarios = load_split(data, "train")
    if train_limit: scenarios = scenarios[:train_limit]
    val_scenarios = load_split(data, "val")
    items = prepare(scenarios, kind)
    val_items = prepare(val_scenarios, kind)
    model = DataflowController(kind, hidden, recurrent, provenance, immediate,
                               persistent).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    updates_total = epochs * int(np.ceil(len(items) / batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, updates_total), eta_min=lr * 0.05)
    history = []
    consumed = updates = 0
    for epoch in range(epochs + 1):
        if epoch % 5 == 0 or epoch == epochs:
            metrics = action_accuracy(model, val_items, device)
            from .evaluate import quick_execution
            metrics["execution_32"] = quick_execution(model, val_scenarios[:32], device)
            history.append({"epoch": epoch, **metrics, "updates": updates,
                            "examples_consumed": consumed,
                            "learning_rate": optimizer.param_groups[0]["lr"]})
            print(kind, "seed", seed, "limit", len(items), history[-1], flush=True)
        if epoch == epochs: break
        model.train()
        epoch_items = items
        if curriculum and epoch < 5:
            epoch_items = [x for x in items if len(x.observations) <= 32]
        elif curriculum and epoch < 10:
            epoch_items = [x for x in items if len(x.observations) <= 64]
        order = np.random.default_rng(seed * 10000 + epoch).permutation(len(epoch_items))
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size].tolist()
            packed = batch(epoch_items, ids, device)
            selected = [epoch_items[i] for i in ids]
            from ncm.observations import task_arrays
            task = {name: torch.from_numpy(np.stack([
                task_arrays(item.scenario.base, False)[name] for item in selected])).to(device)
                    for name in task_arrays(selected[0].scenario.base, False)}
            if decoder == "chunk":
                from .chunks import forward_chunk_sequence
                outputs = forward_chunk_sequence(model, packed, task, chunk_size)
            else:
                outputs = model.forward_sequence(packed, task)
            loss = sequence_loss(outputs, packed, model.kind, model.immediate)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step()
            updates += 1; consumed += int(packed["mask"].sum())
        if device == "mps" and (epoch + 1) % 10 == 0: torch.mps.synchronize()
    model.eval()
    metadata = {"kind": kind, "seed": seed, "epochs": epochs, "batch_size": batch_size,
                "lr": lr, "train_limit": train_limit or len(items), "device": device,
                "hidden": hidden, "recurrent": recurrent, "provenance": provenance,
                "immediate": immediate, "persistent": persistent, "curriculum": curriculum,
                "decoder": decoder, "chunk_size": chunk_size, "data": data}
    save_checkpoint(model, out, **metadata)
    runtime = time.perf_counter() - started
    metrics = {**metadata, "parameters": sum(p.numel() for p in model.parameters()),
               "updates": updates, "examples_consumed": consumed,
               "runtime_seconds": runtime,
               "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
               "final_validation": history[-1]}
    Path(out).with_suffix(".train.json").write_text(json.dumps(metrics, indent=2) + "\n")
    Path(out).with_suffix(".history.json").write_text(json.dumps(history, indent=2) + "\n")
    print("saved", out, json.dumps(metrics), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("df_pointer", "df_categorical"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", default="experiments/neural_dataflow_execution/results/data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--recurrent", type=int, default=128)
    parser.add_argument("--no-provenance", action="store_true")
    parser.add_argument("--immediate", choices=("compositional", "legacy", "bitwise"), default="compositional")
    parser.add_argument("--no-persistent", action="store_true")
    parser.add_argument("--no-curriculum", action="store_true")
    parser.add_argument("--decoder", choices=("autoregressive", "chunk"), default="autoregressive")
    parser.add_argument("--chunk-size", type=int, default=8)
    args = parser.parse_args()
    train(args.kind, args.seed, args.data, args.out, args.epochs, args.batch, args.lr,
          args.device, args.train_limit, args.hidden, args.recurrent,
          not args.no_provenance, args.immediate, not args.no_persistent,
          not args.no_curriculum, args.decoder, args.chunk_size)


if __name__ == "__main__": main()
