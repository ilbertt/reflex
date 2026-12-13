"""Train both matched search policies on one filtered V10–12 stream."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np
from safetensors.numpy import load_file, save_file

from experiments.native_modality_v13.guidance import train as v13
from .runtime import GUIDES, SEEDS, HERE, Policy, inputs, test_encoder


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(rows):
    return sha(json.dumps(rows, separators=(",", ":")).encode())


def write_json(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")


def blocklist(path):
    raw = json.loads(path.read_text())
    if not isinstance(raw, list) or not all(re.fullmatch("[a-f0-9]{64}", s) for s in raw):
        raise ValueError(f"expected a list of graph digests in {path}")
    return set(raw)


@dataclass
class Example:
    case: dict
    graph: list
    origin: list | None
    feedback: list
    utility: float
    structure: str
    dev: bool

    def arguments(self):
        return inputs(self.case["prompt"], self.graph, self.origin, self.feedback)


def dataset(history, blocked_path):
    prior = blocklist(v13.HERE / "blocked-rows.json")
    fresh = blocklist(blocked_path)
    blocked = prior | fresh
    sources, removed, seen = Counter(), defaultdict(Counter), set()
    inventory, structures = defaultdict(set), defaultdict(set)
    data = []
    order = hashlib.sha256()
    for version, case, graph, origin, feedback, utility in v13.examples(history):
        if not graph or len(graph) > 16:
            continue
        target, proposal = digest(case["rows"]), digest(graph)
        if target in blocked or proposal in blocked:
            reason = "both" if {target, proposal} & prior and {target, proposal} & fresh else (
                "v13" if {target, proposal} & prior else "v14")
            removed[str(version)][reason] += 1
            continue
        key = (case["prompt"], str(graph), str(origin), str(feedback), utility)
        if key in seen:
            continue
        seen.add(key)
        group = v13.structure(case["rows"])
        dev = v13.dev_group(group)
        split = "dev" if dev else "train"
        inventory[split + "_target"].add(target)
        inventory[split + "_graph"].add(proposal)
        structures[split].add(group)
        order.update(json.dumps([version, target, key, split], separators=(",", ":")).encode() + b"\n")
        sources[str(version)] += 1
        data.append(Example(case, graph, origin, feedback, utility, group, dev))
    if set(sources) != {"10", "11", "12"} or not all(structures[k] for k in ("dev", "train")):
        raise ValueError("missing historical trajectories or empty split")
    assert not structures["train"] & structures["dev"]
    assert not any(blocked & rows for rows in inventory.values())
    stats = dict(rows=dict(sources), removed_before_deduplication=dict(removed),
                 blocked_v13=len(prior), blocked_v14=len(fresh),
                 blocked_v14_sha256=sha(blocked_path.read_bytes()), blocked_overlap=0,
                 ordered_examples_sha256=order.hexdigest(),
                 structures={k: sorted(v) for k, v in structures.items()})
    return data, stats, {k: sorted(v) for k, v in inventory.items()}


def encode(data, folder):
    test_encoder(folder)
    reference, policy = Policy(folder, original=True), Policy(folder)
    result = np.empty((2, len(data), 122), dtype="<f4")
    for i, example in enumerate(data):
        args = example.arguments()
        original = reference.features(args)
        for guide in (0, 1):
            policy.select(guide, 0)
            encoded = policy.features(args)
            if guide == 0:
                assert encoded == original, i
            else:
                assert encoded[:48*4] == original[:48*4] and encoded[97*4:] == original[97*4:], i
            result[guide, i] = np.frombuffer(encoded, dtype="<f4")
    assert np.isfinite(result).all()
    return result


def export(weights, out):
    """Fixed order is [legacy13, legacy37, legacy73, operands13, operands37, operands73]."""
    checkpoint = out / "policy.safetensors"
    header = out / "weights.h"
    weights = {k: np.ascontiguousarray(v) for k, v in weights.items()}
    save_file(weights, str(checkpoint))
    restored = load_file(str(checkpoint))
    assert restored.keys() == weights.keys()
    lines = ["/* Six fixed V14 rankers. See train.py for array ordering. */"]
    for name, values in weights.items():
        assert values.size % 6 == 0 and np.isfinite(values).all()
        assert restored[name].tobytes() == values.tobytes()
        dims = "".join(f"[{n}]" for n in values.shape)
        body = ",\n".join(v13.array(row) for row in values)
        lines.append("static const float " + name + dims + "={\n" + body + "\n};")
    header.write_text("\n".join(lines) + "\n")
    return dict(weights_sha256=sha(header.read_bytes()), safetensors_sha256=sha(checkpoint.read_bytes()))


def fit(history, blocked_path, out, folder):
    data, stats, inventory = dataset(history, blocked_path)
    features = encode(data, folder)
    dev = np.array([e.dev for e in data])
    utility = np.array([e.utility for e in data], dtype="f")
    prompts = [e.case["prompt"] for e in data]
    stats.update(parameters_per_policy=2977, features=122, hidden=24, epochs=80,
                 batch_size=128, learning_rate=0.001, seeds=list(SEEDS),
                 train=int(sum(~dev)), dev=int(sum(dev)), dev_pairwise={},
                 original_features_matched=len(data), encoder_test=True)
    arrays = []
    for mode, name in enumerate(GUIDES):
        scores = stats["dev_pairwise"][name] = {}
        for seed in SEEDS:
            pairwise, model = v13.train(seed, features[mode], utility, prompts, dev)
            if not np.isfinite(pairwise):
                raise ValueError("empty or nonfinite development score")
            scores[str(seed)] = pairwise
            arrays.append([*model[:3], model[3][0]])
            print(name, seed, pairwise, flush=True)
    weights = dict(zip(("guide_w1", "guide_b1", "guide_w2", "guide_b2"),
                       map(np.stack, zip(*arrays, strict=True)), strict=True))
    assert sum(a.size for a in weights.values()) == 6 * 2977
    stats.update(export(weights, out))
    write_json(out / "row-digests.json", inventory)
    write_json(out / "training.json", stats)
    from .diagnostics import audit
    result = audit(data, features, weights, Policy(folder, weights=out / "weights.h"))
    write_json(out / "diagnostics.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--blocked", type=Path, default=HERE / "blocked-rows.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        fit(args.historical, args.blocked, args.out, Path(work))
