"""Deterministic generation of independently executed syscall traces."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .features import extract_features
from .protocol import reference_actions
from .sandbox import Scenario, SyscallSandbox

SPLIT_SIZES = {"train": 320, "val": 96, "test": 128, "ood": 128}


def make_scenarios(split: str, n: int | None = None) -> list[Scenario]:
    n = n or SPLIT_SIZES[split]
    rng = np.random.default_rng({"train": 1001, "val": 2002, "test": 3003, "ood": 4004}[split])
    ood = split == "ood"
    fds = [2, 4, 7, 99] if ood else [0, 1, 3, 99]
    pointers = [0x9003, 0xA000, 0xA101] if ood else [0x8000, 0x8040, 0x8100]
    lengths = [3, 5, 31, 63, 257] if ood else [1, 2, 4, 8, 16]
    exit_codes = [2, 42, 255] if ood else [0, 1, 7]
    out = []
    for i in range(n):
        op = ("read", "write", "close", "exit")[i % 4]
        fd = int(fds[int(rng.integers(len(fds)))])
        length = int(lengths[int(rng.integers(len(lengths)))])
        if op == "read":
            outcomes = ("success", "partial", "eintr_success", "error")
        elif op == "write":
            outcomes = ("success", "eintr_success", "partial_success", "error") if length > 1 else ("success", "eintr_success", "error")
        elif op == "close":
            outcomes = ("success", "error", "eintr")
        else:
            outcomes = ("success",)
        outcome = outcomes[int(rng.integers(len(outcomes)))]
        scripts = {"success": ("success",), "partial": ("partial",), "error": ("error",),
                   "eintr": ("eintr",), "eintr_success": ("eintr", "success"),
                   "partial_success": ("partial", "success")}
        # Invalid-fd cases have a deterministic terminal error regardless of script.
        if fd == 99 and op != "exit":
            scripts_value = ("error",)
        else:
            scripts_value = scripts[outcome]
        out.append(Scenario(
            scenario_id=f"{split}-{i:04d}", split=split, op=op, fd=fd,
            pointer=int(pointers[int(rng.integers(len(pointers)))]), length=length,
            exit_code=int(exit_codes[int(rng.integers(len(exit_codes)))]),
            outcomes=scripts_value, seed=10_000 * ("train val test ood".split().index(split) + 1) + i,
        ))
    return out


def trace_scenario(s: Scenario) -> tuple[np.ndarray, np.ndarray, SyscallSandbox]:
    env = SyscallSandbox(s)
    features, labels = [], []
    for action in reference_actions(s):
        features.append(extract_features(env))
        labels.append(action)
        env.execute(action)
        if env.halted:
            break
    if not env.verify_final():
        raise AssertionError(f"reference trace failed independent verification: {s.scenario_id}: {env.events}")
    return np.stack(features), np.asarray(labels, dtype="U32"), env


def generate_dataset(root: str | Path) -> dict:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    all_scenarios = {}
    manifest = {"format": 1, "splits": {}, "verification": "every reference trace executed and final outcome checked"}
    for split, n in SPLIT_SIZES.items():
        scenarios = make_scenarios(split)
        xs, ys, owners = [], [], []
        for i, s in enumerate(scenarios):
            x, y, _ = trace_scenario(s)
            xs.append(x)
            ys.append(y)
            owners.extend([i] * len(y))
        x = np.concatenate(xs).astype(np.float32)
        y_names = np.concatenate(ys)
        # Convert names to stable action IDs only after execution verification.
        from .actions import ACTION_INDEX
        y = np.asarray([ACTION_INDEX[a] for a in y_names], dtype=np.int64)
        np.savez_compressed(root / f"{split}.npz", x=x, y=y, scenario_index=np.asarray(owners, dtype=np.int32))
        all_scenarios[split] = [s.to_dict() for s in scenarios]
        manifest["splits"][split] = {"scenarios": len(scenarios), "steps": len(y),
                                     "sha256": hashlib.sha256((root / f"{split}.npz").read_bytes()).hexdigest()}
        print(f"{split}: {len(scenarios)} verified traces, {len(y)} steps", flush=True)
    (root / "scenarios.json").write_text(json.dumps(all_scenarios, indent=2, sort_keys=True) + "\n")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def load_split(root: str | Path, split: str) -> dict[str, np.ndarray]:
    with np.load(Path(root) / f"{split}.npz") as d:
        return {k: d[k] for k in d.files}


def load_scenarios(root: str | Path, split: str) -> list[Scenario]:
    doc = json.loads((Path(root) / "scenarios.json").read_text())
    return [Scenario.from_dict(s) for s in doc[split]]
