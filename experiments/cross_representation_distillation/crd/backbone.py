"""Frozen Qwen task-representation extraction and on-disk activation cache."""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ncm.programs import load_split
from .tasks import prompt_variant, task_prompt

MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
BACKBONE_HIDDEN = 896


def load_backbone(model_id: str = MODEL_ID, device: str = "cpu"):
    dtype = torch.float16 if device == "mps" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, low_cpu_mem_usage=True,
        attn_implementation="eager")
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, tokenizer


def model_prompt(tokenizer, prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": "You are a code model analyzing a computational task."},
         {"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=False)


@torch.no_grad()
def extract_split(model, tokenizer, scenarios, device: str, batch_size: int = 8,
                  max_length: int = 256) -> tuple[dict, dict]:
    prompts = [task_prompt(s, prompt_variant(s)) for s in scenarios]
    model_prompts = [model_prompt(tokenizer, p) for p in prompts]
    # Length sorting reduces padding without changing scenario-indexed outputs.
    order = sorted(range(len(scenarios)), key=lambda i: len(model_prompts[i]))
    hidden: list[torch.Tensor | None] = [None] * len(scenarios)
    pooled: list[torch.Tensor | None] = [None] * len(scenarios)
    token_counts = [0] * len(scenarios)
    forward_batches = 0
    started = time.perf_counter()
    for start in range(0, len(order), batch_size):
        ids = order[start:start + batch_size]
        encoded = tokenizer([model_prompts[i] for i in ids], return_tensors="pt",
                            padding=True, truncation=True, max_length=max_length,
                            add_special_tokens=False).to(device)
        if int(encoded.input_ids.shape[1]) == max_length:
            # Explicitly audit truncation rather than silently losing a stage.
            for i in ids:
                count = len(tokenizer(model_prompts[i], add_special_tokens=False).input_ids)
                if count > max_length:
                    raise ValueError(f"prompt too long: {scenarios[i].scenario_id} has {count} tokens")
        output = model.model(**encoded, use_cache=False).last_hidden_state
        mask = encoded.attention_mask.bool()
        for row, i in enumerate(ids):
            n = int(mask[row].sum())
            h = output[row, :n].detach().to("cpu", torch.float16).clone()
            hidden[i] = h
            pooled[i] = h.float().mean(0).to(torch.float16)
            token_counts[i] = n
        forward_batches += 1
        if forward_batches % 10 == 0:
            print(f"encoded {min(start + batch_size, len(order))}/{len(order)} prompts", flush=True)
    if device == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - started
    random_pooled = []
    for scenario in scenarios:
        seed = int.from_bytes(hashlib.sha256(("random:" + scenario.scenario_id).encode()).digest()[:8], "little")
        generator = torch.Generator().manual_seed(seed)
        random_pooled.append(torch.randn(BACKBONE_HIDDEN, generator=generator).to(torch.float16))
    data = {
        "format": 1,
        "model_id": model.config.name_or_path,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "hidden_size": int(model.config.hidden_size),
        "scenario_ids": [s.scenario_id for s in scenarios],
        "prompt_sha256": [hashlib.sha256(p.encode()).hexdigest() for p in prompts],
        "hidden": hidden,
        "pooled": torch.stack(pooled),
        "random_pooled": torch.stack(random_pooled),
        "token_counts": token_counts,
    }
    stats = {"scenarios": len(scenarios), "logical_backbone_forwards": len(scenarios),
             "forward_batches": forward_batches, "wall_seconds": elapsed,
             "scenarios_per_second": len(scenarios) / elapsed,
             "mean_tokens": float(np.mean(token_counts)), "max_tokens": max(token_counts),
             "truncated_prompts": 0}
    return data, stats


class RepCache:
    """Scenario-indexed variable-length hidden states with deterministic controls."""
    def __init__(self, path: str | Path):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.data = payload
        self.ids = payload["scenario_ids"]
        self.index = {value: i for i, value in enumerate(self.ids)}
        n = len(self.ids)
        self.permutation = np.random.default_rng(981723).permutation(n).tolist()

    def __len__(self):
        return len(self.ids)

    def selected(self, scenario_id: str, condition: str) -> int:
        index = self.index[scenario_id]
        return self.permutation[index] if condition.endswith("shuffled") else index

    def one(self, scenario_id: str, condition: str) -> dict:
        index = self.selected(scenario_id, condition)
        if condition == "static_random":
            pooled = self.data["random_pooled"][self.index[scenario_id]]
        else:
            pooled = self.data["pooled"][index]
        return {"hidden": self.data["hidden"][index], "pooled": pooled,
                "length": self.data["hidden"][index].shape[0]}

    def batch(self, scenario_ids: list[str], condition: str, device: str) -> dict:
        items = [self.one(s, condition) for s in scenario_ids]
        length = max(x["length"] for x in items)
        hidden_size = self.data["hidden_size"]
        hidden = torch.zeros(len(items), length, hidden_size, dtype=torch.float32)
        mask = torch.zeros(len(items), length, dtype=torch.bool)
        for row, item in enumerate(items):
            n = item["length"]
            hidden[row, :n] = item["hidden"].float()
            mask[row, :n] = True
        return {"hidden": hidden.to(device), "mask": mask.to(device),
                "pooled": torch.stack([x["pooled"] for x in items]).float().to(device)}


@torch.no_grad()
def benchmark_backbone(model_id: str, prompts: list[str], devices=("cpu", "mps"),
                       batch_size: int = 4) -> dict:
    results = {}
    for device in devices:
        if device == "mps" and not torch.backends.mps.is_available():
            continue
        model, tokenizer = load_backbone(model_id, device)
        text = [model_prompt(tokenizer, p) for p in prompts]
        encoded = tokenizer(text, return_tensors="pt", padding=True,
                            add_special_tokens=False).to(device)
        # One warm-up, then a measured batch; no generation.
        model.model(**encoded, use_cache=False)
        if device == "mps": torch.mps.synchronize()
        start = time.perf_counter()
        model.model(**encoded, use_cache=False)
        if device == "mps": torch.mps.synchronize()
        elapsed = time.perf_counter() - start
        results[device] = {"batch": len(text), "tokens_per_sequence": int(encoded.input_ids.shape[1]),
                           "wall_seconds": elapsed, "milliseconds_per_prompt": elapsed / len(text) * 1000,
                           "dtype": str(next(model.parameters()).dtype),
                           "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2}
        del model, encoded
        if device == "mps": torch.mps.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="experiments/cross_representation_distillation/results/data")
    parser.add_argument("--out", default="experiments/cross_representation_distillation/results/representations")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test", "ood"])
    parser.add_argument("--benchmark-only", action="store_true")
    args = parser.parse_args()
    if args.benchmark_only:
        scenarios = load_split(args.data, "val")[:8]
        result = benchmark_backbone(args.model, [task_prompt(s) for s in scenarios])
        print(json.dumps(result, indent=2))
        return
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_backbone(args.model, args.device)
    manifest = {"model_id": args.model, "device": args.device,
                "backbone_trainable_parameters": 0, "splits": {}}
    for split in args.splits:
        scenarios = load_split(args.data, split)
        data, stats = extract_split(model, tokenizer, scenarios, args.device, args.batch)
        torch.save(data, out / f"{split}.pt")
        manifest["splits"][split] = stats
        print(split, json.dumps(stats), flush=True)
    manifest["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
