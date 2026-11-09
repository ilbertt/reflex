"""Latent-plan probes, collapse measurements, and causal plan-use ablations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ncm.observations import ncm_observation, task_arrays
from ncm.programs import load_split
from .backbone import RepCache
from .execution import rollout, summarize
from .model import load_conditioned


@torch.no_grad()
def extract_plans(model, scenarios, cache, device="cpu", batch_size=32):
    vectors = []
    for start in range(0, len(scenarios), batch_size):
        selected = scenarios[start:start + batch_size]
        tasks = {name: [] for name in task_arrays(selected[0], False)}
        initial = []
        for scenario in selected:
            arrays = task_arrays(scenario, False)
            for name in tasks: tasks[name].append(arrays[name])
            initial.append(ncm_observation(scenario.initial_machine())[0])
        task = {name: torch.from_numpy(np.stack(value)).to(device) for name, value in tasks.items()}
        reps = cache.batch([s.scenario_id for s in selected], model.condition, device)
        values = torch.from_numpy(np.stack(initial)).to(device)
        _, condition = model.prepare_condition(task, reps, values)
        vectors.append(condition["plan"].mean(1).cpu())
    return torch.cat(vectors).float()


def linear_probe(train_x, train_y, test_x, test_y, seed=0, steps=300):
    classes = sorted(set(train_y))
    if len(classes) < 2: return None
    index = {name: i for i, name in enumerate(classes)}
    keep = [i for i, y in enumerate(test_y) if y in index]
    if not keep: return None
    torch.manual_seed(seed)
    train_x = torch.nn.functional.normalize(train_x, dim=-1)
    test_x = torch.nn.functional.normalize(test_x[keep], dim=-1)
    target = torch.tensor([index[y] for y in train_y])
    classifier = torch.nn.Linear(train_x.shape[1], len(classes))
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=0.03, weight_decay=1e-3)
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(classifier(train_x), target)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    prediction = classifier(test_x).argmax(-1).numpy()
    actual = np.asarray([index[test_y[i]] for i in keep])
    return {"accuracy": float(np.mean(prediction == actual)), "train_examples": len(train_y),
            "test_examples": len(keep), "classes": len(classes),
            "majority_chance": float(max(train_y.count(c) for c in classes) / len(train_y)),
            "final_loss": float(loss)}


def representation_stats(vectors: torch.Tensor) -> dict:
    normalized = torch.nn.functional.normalize(vectors, dim=-1)
    similarity = normalized @ normalized.T
    off_diagonal = similarity[~torch.eye(len(vectors), dtype=torch.bool)]
    singular = np.linalg.svd(vectors.numpy() - vectors.mean(0, keepdim=True).numpy(),
                             full_matrices=False, compute_uv=False)
    probabilities = singular / max(float(singular.sum()), 1e-12)
    entropy = -float(np.sum(probabilities * np.log(probabilities + 1e-12)))
    return {"mean_off_diagonal_cosine": float(off_diagonal.mean()),
            "std_off_diagonal_cosine": float(off_diagonal.std()),
            "mean_dimension_std": float(vectors.std(0, unbiased=False).mean()),
            "effective_rank": float(np.exp(entropy)),
            "vectors": len(vectors), "dimensions": vectors.shape[1]}


def run_diagnostics(checkpoint: str, data: str, representations: str,
                    device="cpu", usage_limit=64) -> dict:
    model, metadata = load_conditioned(checkpoint, device)
    if not model.condition.startswith("latent"):
        raise ValueError("latent diagnostics require latent or latent_distill")
    splits = {split: load_split(data, split) for split in ("train", "test")}
    caches = {split: RepCache(Path(representations) / f"{split}.pt") for split in splits}
    plans = {split: extract_plans(model, scenarios, caches[split], device)
             for split, scenarios in splits.items()}
    train_family = ["+".join(s.components) for s in splits["train"]]
    test_family = ["+".join(s.components) for s in splits["test"]]
    family_probe = linear_probe(plans["train"], train_family, plans["test"], test_family)
    train_const = [i for i, s in enumerate(splits["train"]) if s.components == ("const_shift",)]
    test_const = [i for i, s in enumerate(splits["test"]) if s.components == ("const_shift",)]
    parameter_probe = linear_probe(
        plans["train"][train_const], [str(splits["train"][i].params[0]) for i in train_const],
        plans["test"][test_const], [str(splits["test"][i].params[0]) for i in test_const])
    cohort = splits["test"][:usage_limit]
    usage = {}
    for mode in (None, "zero", "reverse"):
        rows = [rollout(model, s, caches["test"], device, plan_ablation=mode) for s in cohort]
        usage[mode or "normal"] = summarize(rows)
    return {"condition": model.condition, "checkpoint_metadata": metadata["metadata"],
            "family_probe": family_probe, "const_shift_parameter_probe": parameter_probe,
            "collapse_train": representation_stats(plans["train"]),
            "collapse_test": representation_stats(plans["test"]),
            "plan_use_ablation_same_cohort": usage,
            "interpretation_warning": "Probe accuracy does not establish mechanism; zero/reverse ablations measure behavioral plan use on one cohort."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="experiments/cross_representation_distillation/results/data")
    parser.add_argument("--representations", default="experiments/cross_representation_distillation/results/representations")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--usage-limit", type=int, default=64)
    args = parser.parse_args()
    result = run_diagnostics(args.checkpoint, args.data, args.representations,
                             args.device, args.usage_limit)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
