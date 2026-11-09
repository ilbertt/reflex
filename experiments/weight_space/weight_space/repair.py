"""Development-only diagnosis and gradient-free localized weight repair."""
from __future__ import annotations

import argparse
import copy
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .actions import ACTION_INDEX, N_ACTIONS, OPERATIONS
from .dataset import load_scenarios, load_split, trace_scenario
from .evaluate import rollout, summarize_rollouts
from .models import StructuredController, count_parameters, load_checkpoint, save_checkpoint
from .protocol import Rule, programming_rules
from .sandbox import STATUS_INDEX, Scenario
from .train import action_metrics


def repair_rules() -> list[Rule]:
    return [r for r in programming_rules()
            if r.op == "write" and (r.status == "partial" or r.pc >= 11)]


def repair_scenarios(data: str | Path, split: str) -> list[Scenario]:
    return [s for s in load_scenarios(data, split)
            if s.op == "write" and s.outcomes[0] == "partial" and s.fd != 99]


def make_partial_scenarios(split: str, n: int) -> list[Scenario]:
    """Dedicated repair cohorts; development and held-out arguments are disjoint."""
    assert split in ("repair_dev", "repair_holdout")
    dev = split == "repair_dev"
    rng = np.random.default_rng(7007 if dev else 8008)
    fds = [0, 1, 3] if dev else [2, 4, 7]
    ptrs = [0x8000, 0x8040, 0x8100] if dev else [0x9003, 0xA000, 0xA101]
    lens = [2, 4, 8, 16] if dev else [3, 5, 31, 63, 257]
    return [Scenario(f"{split}-{i:03d}", split, "write", fd=int(fds[i % len(fds)]),
                     pointer=int(ptrs[(i // 2) % len(ptrs)]),
                     length=int(lens[int(rng.integers(len(lens)))]),
                     outcomes=("partial", "success"), seed=(70000 if dev else 80000) + i)
            for i in range(n)]


def regression_scenarios(data: str | Path, split: str) -> list[Scenario]:
    target = {s.scenario_id for s in repair_scenarios(data, split)}
    return [s for s in load_scenarios(data, split) if s.scenario_id not in target]


def subset_static(model, data, scenarios, device):
    if scenarios[0].split.startswith("repair_"):
        traces = [trace_scenario(s) for s in scenarios]
        d = {"x": np.concatenate([t[0] for t in traces]),
             "y": np.concatenate([np.asarray([ACTION_INDEX[a] for a in t[1]], dtype=np.int64)
                                  for t in traces])}
        return action_metrics(model, d, device)
    ids = {s.scenario_id for s in scenarios}
    split = scenarios[0].split
    owners = load_scenarios(data, split)
    d = load_split(data, split)
    keep = np.asarray([i for i, owner in enumerate(d["scenario_index"])
                       if owners[int(owner)].scenario_id in ids])
    return action_metrics(model, {k: v[keep] for k, v in d.items()}, device)


def evaluate_subset(model, data, scenarios, device, details=False):
    rows = [rollout(model, s, device, capture=details) for s in scenarios]
    return {"teacher_forced": subset_static(model, data, scenarios, device),
            "closed_loop": summarize_rollouts(rows),
            **({"rollouts": rows} if details else {})}


def set_rule_unit(model: StructuredController, unit: int, rule: Rule, strength: float = 32.0):
    """Overwrite one reserved hidden unit and its output column directly."""
    with torch.no_grad():
        model.input.weight[unit].zero_()
        model.input.bias[unit] = 0.0
        model.output.weight[:, unit].zero_()
        model.input.weight[unit, rule.pc] = 1.0
        model.input.weight[unit, 16 + OPERATIONS.index(rule.op)] = 1.0
        n = 2
        if rule.status is not None:
            model.input.weight[unit, 20 + STATUS_INDEX[rule.status]] = 1.0
            n += 1
        model.input.bias[unit] = -float(n - 1)
        # Suppress arbitrary pre-existing logits only in this exact context.
        model.output.weight[:, unit] = -strength
        model.output.weight[ACTION_INDEX[rule.action], unit] = strength


def direct_patch(original: StructuredController) -> StructuredController:
    patched = copy.deepcopy(original)
    rules = repair_rules()
    units = list(range(original.hidden_size - len(rules), original.hidden_size))
    for unit, rule in zip(units, rules):
        set_rule_unit(patched, unit, rule)
    return patched


def patch_delta(original, patched) -> dict:
    delta = {}
    total_l2 = 0.0
    total_max = 0.0
    nnz = 0
    changed = 0
    with torch.no_grad():
        for name, p in patched.state_dict().items():
            d = p - original.state_dict()[name]
            nz = d != 0
            nnz += int(nz.sum())
            total_l2 += float((d.float() ** 2).sum())
            if d.numel():
                total_max = max(total_max, float(d.abs().max()))
            if nz.any():
                delta[name] = int(nz.sum())
        changed = nnz
    return {"changed_weights": changed, "total_weights": count_parameters(original),
            "fraction_changed": changed / count_parameters(original),
            "l2_magnitude": total_l2**0.5, "max_abs_change": total_max,
            "changed_by_tensor": delta}


def random_magnitude_patch(original, delta_stats, seed=777):
    """Negative control: same support and global L2, random directed values."""
    rng = torch.Generator().manual_seed(seed)
    patched = copy.deepcopy(original)
    with torch.no_grad():
        for name, p in patched.state_dict().items():
            if name not in delta_stats["changed_by_tensor"]:
                continue
            # Match exact changed support of the corresponding real patch.
            # The support mask is passed through a temporary attribute below.
    # Reconstruct support from a fresh deterministic direct patch, not outcomes.
    reference = direct_patch(original)
    with torch.no_grad():
        for name, p in patched.state_dict().items():
            mask = reference.state_dict()[name] != original.state_dict()[name]
            if mask.any():
                noise = torch.randn(p.shape, generator=rng).to(p.device)[mask]
                p[mask] = original.state_dict()[name][mask] + noise
        current = patch_delta(original, patched)["l2_magnitude"]
        scale = delta_stats["l2_magnitude"] / current
        for name, p in patched.state_dict().items():
            mask = reference.state_dict()[name] != original.state_dict()[name]
            if mask.any():
                p[mask] = original.state_dict()[name][mask] + (p[mask] - original.state_dict()[name][mask]) * scale
    return patched


def finetune(original, data, scenarios, device, epochs=30, lr=3e-3):
    model = copy.deepcopy(original)
    model.train()
    split = scenarios[0].split
    ids = {s.scenario_id for s in scenarios}
    if split.startswith("repair_"):
        traces = [trace_scenario(s) for s in scenarios]
        x_np = np.concatenate([t[0] for t in traces])
        y_np = np.concatenate([np.asarray([ACTION_INDEX[a] for a in t[1]], dtype=np.int64) for t in traces])
    else:
        owners = load_scenarios(data, split)
        d = load_split(data, split)
        keep = np.asarray([i for i, owner in enumerate(d["scenario_index"])
                           if owners[int(owner)].scenario_id in ids])
        x_np, y_np = d["x"][keep], d["y"][keep]
    x = torch.from_numpy(x_np).to(device)
    y = torch.from_numpy(y_np).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    t0 = time.perf_counter()
    for _ in range(epochs):
        for start in range(0, len(y), 64):
            xb, yb = x[start:start + 64], y[start:start + 64]
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    return model, {"epochs": epochs, "examples_consumed": epochs * len(y),
                   "runtime_seconds": time.perf_counter() - t0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--original", default="experiments/weight_space/checkpoints/repair_original.pt")
    p.add_argument("--data", default="experiments/weight_space/results/data")
    p.add_argument("--out-dir", default="experiments/weight_space/results/repair")
    p.add_argument("--ckpt-dir", default="experiments/weight_space/checkpoints")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()
    original, _ = load_checkpoint(args.original, args.device)
    dev = make_partial_scenarios("repair_dev", 24)
    test = make_partial_scenarios("repair_holdout", 32)
    regression = regression_scenarios(args.data, "test")
    # Diagnose only on development traces. No test metric influences the edit.
    diagnosis = evaluate_subset(original, args.data, dev, args.device, details=True)
    patched = direct_patch(original)
    stats = patch_delta(original, patched)
    random = random_magnitude_patch(original, stats)
    tuned, tuning = finetune(original, args.data, dev, args.device)
    ck = Path(args.ckpt_dir)
    save_checkpoint(patched, ck / "repair_patched.pt", method="direct_rule_graft", dev_scenarios=len(dev))
    save_checkpoint(random, ck / "repair_random_patch.pt", method="magnitude_matched_random", seed=777)
    save_checkpoint(tuned, ck / "repair_finetuned.pt", method="adamw_dev_only", **tuning)
    with torch.no_grad():
        weight_inspection = {
            "status_input_column_l2": original.input.weight[:, 20:25].norm(dim=0).cpu().tolist(),
            "reserved_unit_input_l2": original.input.weight[-len(repair_rules()):].norm(dim=1).cpu().tolist(),
            "output_row_l2": original.output.weight.norm(dim=1).cpu().tolist(),
        }
    out = {"development_scenarios": [s.to_dict() for s in dev],
           "held_out_scenarios": [s.to_dict() for s in test],
           "weight_inspection": weight_inspection,
           "failure_hypothesis": "No partial-write training leaves partial status and PC slots 11-13 unprogrammed; graft exact reserved-unit conjunctions.",
           "repair_rules": [r.__dict__ for r in repair_rules()], "edit": stats,
           "random_edit": patch_delta(original, random), "finetuning": tuning,
           "models": {}}
    for name, model in (("original", original), ("patched", patched),
                        ("random_patch", random), ("finetuned", tuned)):
        out["models"][name] = {
            "development": evaluate_subset(model, args.data, dev, args.device),
            "held_out_failures": evaluate_subset(model, args.data, test, args.device),
            "held_out_regression": evaluate_subset(model, args.data, regression, args.device),
        }
    out["diagnosis_examples"] = diagnosis["rollouts"]
    out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    path = Path(args.out_dir)
    path.mkdir(parents=True, exist_ok=True)
    (path / "metrics.json").write_text(json.dumps(out, indent=2) + "\n")
    (path / "failures.json").write_text(json.dumps(diagnosis, indent=2) + "\n")
    print(json.dumps({"edit": stats, "models": out["models"]}, indent=2))


if __name__ == "__main__":
    main()
