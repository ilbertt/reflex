"""Compare two complete v15 evidence directories, retaining every non-clock field."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path
import re
import sys

from .study.report import summarize
from .study.run import ARMS

CLOCK = ("ms", "restore_ms", "median_ms", "total_ms")
BLOBS = ("study/leaves.bin", "demos/garden.bin", "demos/expenses.bin")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)


def compare(name, a, b):
    left, right = canonical(a), canonical(b)
    if left != right:
        lines = difflib.unified_diff(left.splitlines(), right.splitlines(),
                                     "original/" + name, "new/" + name, lineterm="")
        raise ValueError("\n".join(lines))


def omit_clocks(obj):
    if isinstance(obj, dict):
        return {k: omit_clocks(v) for k, v in obj.items() if k not in CLOCK}
    if isinstance(obj, list):
        return [omit_clocks(v) for v in obj]
    return obj


def read(directory):
    def load(name):
        data = json.loads((directory / name).read_text())
        if not data:
            raise ValueError("empty " + name)
        return data

    raw = load("study/trials.json")
    metrics = load("study/metrics.json")
    images = load("images.json")
    load("demos/product.json")  # Existence and readability only, not a result comparison.
    blobs = {}
    for name in BLOBS:
        data = (directory / name).read_bytes()
        if not data:
            raise ValueError("empty " + name)
        blobs[name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    compare("checkpoint metadata", blobs[BLOBS[0]],
            dict(bytes=raw["checkpoint_bytes"], sha256=raw["checkpoint_sha256"]))
    for name in ("reflex-v15.elf", "reflex-v15-uefi.img"):
        record = images["images"][name]
        if record["bytes"] <= 0 or not re.fullmatch("[0-9a-f]{64}", record["sha256"]):
            raise ValueError("invalid image metadata for " + name)
    compare("panel", {a: 16 for a in ARMS},
            {a: len(run["rows"]) for a, run in raw["sessions"].items()})
    if len(raw["acquisition"]) != 3:
        raise ValueError("incomplete acquisition")
    return raw, metrics, images, blobs


def check(original, new):
    if original.samefile(new):
        raise ValueError("two different evidence directories required")
    a, b = read(original), read(new)
    for i, name in enumerate(("study/trials.json", "study/metrics.json", "images.json", "snapshots")):
        compare(name, omit_clocks(a[i]) if i < 2 else a[i], omit_clocks(b[i]) if i < 2 else b[i])
    for raw, metrics, _, _ in (a, b):
        compare("metrics recomputation", metrics, summarize(raw))
    raw, metrics, images, blobs = b
    rows = [r for s in raw["sessions"].values() for r in s["rows"]]
    repeats = [r["repeat"] for r in rows if "repeat" in r]
    return dict(matched=True, trials=len(rows), repeats=len(repeats),
                tested_updates=sum(r["tested"] for r in rows + repeats),
                correct={name: arm["correct"] for name, arm in metrics["arms"].items()},
                omitted_research_clocks=CLOCK, product_json_compared=False,
                image_metadata=images, identical_snapshots=blobs,
                deterministic_trials_sha256=hashlib.sha256(
                    canonical(omit_clocks(raw)).encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("new", type=Path)
    opts = parser.parse_args()
    try:
        print(canonical(check(opts.original, opts.new)))
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as error:
        sys.exit(f"Replay comparison failed ({type(error).__name__})\n{error}")
