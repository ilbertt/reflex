"""Deterministic raw-state recurrent trace generation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .fields import FIELD_OPS, encode, reference_fields
from .machine import RawSandbox, Scenario
from .observations import observe

SIZES = {"train": 512, "val": 128, "test": 192, "ood": 192}
TRAIN_PAIRS = (("read", "read"), ("read", "write"), ("write", "write"), ("write", "close"))
HELDOUT_PAIRS = (("write", "read"), ("read", "close"))
ALL_PAIRS = TRAIN_PAIRS + HELDOUT_PAIRS


def _outcome_script(op, rng):
    if op == "read": choices = (("success",), ("partial",), ("eintr", "success"), ("error",))
    elif op == "write": choices = (("success",), ("partial", "success"), ("eintr", "success"), ("error",))
    else: choices = (("success",), ("error",), ("eintr",))
    return choices[int(rng.integers(len(choices)))]


def make_scenarios(split, n=None):
    n = n or SIZES[split]
    rng = np.random.default_rng({"train": 1101, "val": 2202, "test": 3303, "ood": 4404}[split])
    ood = split == "ood"
    fds = [2, 4, 7, 99] if ood else [0, 1, 3, 99]
    ptrs = [0x9003, 0xA000, 0xA101] if ood else [0x8000, 0x8040, 0x8100]
    lens = [3, 5, 31, 63, 257] if ood else [1, 2, 4, 8, 16]
    pcs = [0x1800, 0x2800, 0x4800] if ood else [0x2000, 0x3000, 0x4000]
    out = []
    for i in range(n):
        pairs = ALL_PAIRS if split in ("val", "test") else (HELDOUT_PAIRS + TRAIN_PAIRS if ood else TRAIN_PAIRS)
        if ood and i < n // 2: pairs = HELDOUT_PAIRS
        ops = pairs[i % len(pairs)]
        fd = int(fds[int(rng.integers(len(fds)))])
        length = int(lens[int(rng.integers(len(lens)))])
        outcomes = []
        for op in ops:
            script = ("error",) if fd == 99 else _outcome_script(op, rng)
            if op == "write" and length == 1 and script[0] == "partial":
                script = ("success",)  # a one-byte short-write script cannot be partial
            outcomes.extend(script)
            if script[-1] in ("error", "eintr"): break
        out.append(Scenario(f"{split}-{i:04d}", split, tuple(ops), fd,
                            int(ptrs[int(rng.integers(len(ptrs)))]), length,
                            tuple(outcomes), int(pcs[int(rng.integers(len(pcs)))]),
                            (100000 if not ood else 200000) + i + {"train": 0, "val": 10000, "test": 20000, "ood": 0}[split]))
    return out


def trace(s):
    env = RawSandbox(s); xs, fields = [], []
    for f in reference_fields(s):
        xs.append(observe(env)); fields.append(f); env.execute(encode(f))
        if env.halted: break
    if not env.verify_final(): raise AssertionError((s.scenario_id, env.events))
    y = np.asarray([[FIELD_OPS.index(f.op), f.rd, f.rs1, f.rs2, f.imm] for f in fields], dtype=np.int64)
    return np.stack(xs), y, env


def generate(root):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    manifest = {"format": 2, "observation": "raw", "splits": {}}
    all_s = {}
    for split in SIZES:
        scenarios = make_scenarios(split); traces = [trace(s) for s in scenarios]
        x = np.concatenate([t[0] for t in traces]).astype(np.float32)
        y = np.concatenate([t[1] for t in traces])
        owners = np.concatenate([np.full(len(t[1]), i, dtype=np.int32) for i, t in enumerate(traces)])
        np.savez_compressed(root / f"{split}.npz", x=x, y=y, scenario_index=owners)
        all_s[split] = [s.to_dict() for s in scenarios]
        manifest["splits"][split] = {"scenarios": len(scenarios), "steps": len(y),
            "sha256": hashlib.sha256((root / f"{split}.npz").read_bytes()).hexdigest()}
        print(split, len(scenarios), len(y), flush=True)
    (root / "scenarios.json").write_text(json.dumps(all_s, indent=2) + "\n")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def load_split(root, split):
    with np.load(Path(root) / f"{split}.npz") as d: return {k: d[k] for k in d.files}


def load_scenarios(root, split):
    return [Scenario.from_dict(s) for s in json.loads((Path(root) / "scenarios.json").read_text())[split]]
