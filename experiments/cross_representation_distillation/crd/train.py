"""Supervised native-action training with cached frozen representations."""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

from ncm.model import exact_actions, field_masks, sequence_loss
from ncm.observations import action_target
from ncm.programs import load_split
from ncm.train import batch as ncm_batch
from ncm.train import prepare
from .backbone import RepCache
from .model import ConditionedController, distillation_loss, save_conditioned


def make_batch(items, indices, device, cache: RepCache | None, condition: str,
               include_program: bool = False):
    values, feedback, task, targets, mask = ncm_batch(items, indices, device)
    ids = [items[i][0].scenario_id for i in indices]
    reps = cache.batch(ids, condition, device) if cache is not None else None
    programs = program_mask = None
    if include_program:
        selected = [items[i][0] for i in indices]
        length = max(len(s.program) for s in selected)
        programs = np.zeros((len(selected), length, 6), dtype=np.int64)
        program_mask = np.zeros((len(selected), length), dtype=np.bool_)
        for row, scenario in enumerate(selected):
            targets_static = np.stack([action_target(a) for a in scenario.program])
            programs[row, :len(targets_static)] = targets_static
            program_mask[row, :len(targets_static)] = True
        programs = torch.from_numpy(programs).to(device)
        program_mask = torch.from_numpy(program_mask).to(device)
    return values, feedback, task, targets, mask, reps, programs, program_mask


@torch.no_grad()
def action_accuracy(model, items, device, cache=None, batch_size=32,
                    by_scenario: bool = False):
    model.eval()
    exact = op_correct = total = 0
    scenario_metrics = []
    fields = {name: [0, 0] for name in ("dst", "src1", "src2", "const", "branch")}
    for start in range(0, len(items), batch_size):
        ids = list(range(start, min(start + batch_size, len(items))))
        values, feedback, task, targets, mask, reps, _, _ = make_batch(
            items, ids, device, cache, model.condition)
        outputs = model.forward_sequence(values, feedback, task, reps)
        e, o, n = exact_actions(outputs, targets, mask, model.kind)
        exact += e; op_correct += o; total += n
        if by_scenario:
            op_match = outputs["op"].argmax(-1) == targets[..., 0]
            # Reuse exact-action logic one scenario at a time for auditable bins.
            for row, item in enumerate(items[start:start + len(ids)]):
                one = {name: value[row:row + 1] for name, value in outputs.items()
                       if name != "plan" and value is not None}
                se, _, sn = exact_actions(one, targets[row:row + 1], mask[row:row + 1], model.kind)
                scenario_metrics.append({"scenario_id": item[0].scenario_id,
                                         "reference_steps": item[0].reference_steps,
                                         "exact": se, "steps": sn})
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
    result = {"action_accuracy": exact / max(total, 1),
              "operation_accuracy": op_correct / max(total, 1), "steps": total,
              "field_accuracy": {name: correct / count if count else None
                                 for name, (correct, count) in fields.items()}}
    if by_scenario:
        result["scenario_metrics"] = scenario_metrics
    return result


def _quick_execution(model, scenarios, cache, device) -> dict:
    from .execution import rollout
    rows = [rollout(model, s, cache, device) for s in scenarios]
    return {"scenarios": len(rows), "task_success": float(np.mean([r["success"] for r in rows])),
            "completion": float(np.mean([r["completed"] for r in rows]))}


def train(condition: str, seed: int, data: str, representations: str, out: str,
          epochs: int = 35, batch_size: int = 16, lr: float = 0.001,
          device: str = "cpu", train_limit: int = 0, hidden: int = 96,
          recurrent: int = 128, plans: int = 8, distill_weight: float = 0.1,
          curriculum: bool = True):
    torch.manual_seed(seed); np.random.seed(seed)
    started = time.perf_counter()
    scenarios = load_split(data, "train")
    if train_limit: scenarios = scenarios[:train_limit]
    val_scenarios = load_split(data, "val")
    items = prepare(scenarios, "ncm_attention")
    val_items = prepare(val_scenarios, "ncm_attention")
    train_cache = RepCache(Path(representations) / "train.pt") if condition != "scratch" else None
    val_cache = RepCache(Path(representations) / "val.pt") if condition != "scratch" else None
    model = ConditionedController(condition, hidden, recurrent, plans=plans).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    full_updates = epochs * int(np.ceil(len(items) / batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, full_updates), eta_min=lr * 0.05)
    history = []
    consumed = updates = 0
    last_distill = {}
    for epoch in range(epochs + 1):
        if epoch % 5 == 0 or epoch == epochs:
            metrics = action_accuracy(model, val_items, device, val_cache)
            metrics["execution_32"] = _quick_execution(model, val_scenarios[:32], val_cache, device)
            history.append({"epoch": epoch, **metrics, "updates": updates,
                            "examples_consumed": consumed, "distillation": last_distill,
                            "learning_rate": optimizer.param_groups[0]["lr"]})
            print(condition, "seed", seed, "limit", len(items), history[-1], flush=True)
        if epoch == epochs: break
        model.train()
        epoch_items = items
        if curriculum and epoch < 5:
            epoch_items = [x for x in items if x[0].reference_steps <= 24]
        elif curriculum and epoch < 10:
            epoch_items = [x for x in items if x[0].reference_steps <= 48]
        order = np.random.default_rng(seed * 10000 + epoch).permutation(len(epoch_items))
        distill_stats = []
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size].tolist()
            values, feedback, task, targets, mask, reps, programs, program_mask = make_batch(
                epoch_items, ids, device, train_cache, condition, condition == "latent_distill")
            outputs = model.forward_sequence(values, feedback, task, reps)
            action_loss = sequence_loss(outputs, targets, mask, model.kind)
            loss = action_loss
            if condition == "latent_distill":
                d_loss, stats = distillation_loss(model, outputs["plan"], programs, program_mask)
                loss = loss + distill_weight * d_loss
                distill_stats.append(stats)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step()
            updates += 1; consumed += int(mask.sum())
        if distill_stats:
            last_distill = {k: float(np.mean([x[k] for x in distill_stats]))
                            for k in distill_stats[0]}
        if distill_stats and (epoch % 5 == 4):
            print("distill", epoch + 1, last_distill, flush=True)
        if device == "mps" and (epoch + 1) % 10 == 0:
            torch.mps.synchronize()
    model.eval()
    metadata = {"condition": condition, "seed": seed, "epochs": epochs,
                "batch_size": batch_size, "lr": lr, "train_limit": train_limit or len(items),
                "device": device, "hidden": hidden, "recurrent": recurrent,
                "plans": plans, "distill_weight": distill_weight,
                "curriculum": curriculum, "representation_cache": representations}
    save_conditioned(model, out, **metadata)
    runtime = time.perf_counter() - started
    metrics = {**metadata, "parameters": parameters,
               "inference_parameters": model.inference_parameters(), "updates": updates,
               "examples_consumed": consumed, "runtime_seconds": runtime,
               "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
               "final_validation": history[-1]}
    Path(out).with_suffix(".train.json").write_text(json.dumps(metrics, indent=2) + "\n")
    Path(out).with_suffix(".history.json").write_text(json.dumps(history, indent=2) + "\n")
    print("saved", out, json.dumps(metrics), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", default="experiments/cross_representation_distillation/results/data")
    parser.add_argument("--representations", default="experiments/cross_representation_distillation/results/representations")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--recurrent", type=int, default=128)
    parser.add_argument("--plans", type=int, default=8)
    parser.add_argument("--distill-weight", type=float, default=0.1)
    parser.add_argument("--no-curriculum", action="store_true")
    args = parser.parse_args()
    train(args.condition, args.seed, args.data, args.representations, args.out,
          args.epochs, args.batch, args.lr, args.device, args.train_limit,
          args.hidden, args.recurrent, args.plans, args.distill_weight,
          not args.no_curriculum)


if __name__ == "__main__":
    main()
