"""Rebuild paired rows and family/duplicate-safe splits from verification artifacts."""
import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from convert import convert
import wire

NATIVE_OFFSET = wire.MODEL_OFFSET
BYTE_OFFSET = NATIVE_OFFSET + wire.VOCAB_SIZE
TOKENIZER_SHA256 = "3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81"
UPSTREAM_REVISION = "31ec3af03ce17c3179488357e24adcf0b3db738e"
MODEL_REVISION = "e3dd18c9f97bda59264b8b9010fb4e5d3d2e6ede"
SPLITS = ("train", "validation", "test", "held_out_family")
FAMILY_ALIASES = {
    "arkanoid": "brick_breaker", "paddle": "brick_breaker",
    "brickbreaker": "brick_breaker", "brick_breaker": "brick_breaker",
    "flappy": "flappy_bird", "flappy_bird": "flappy_bird",
    "mandelbrot": "fractal", "falling_sand": "sand",
}


def digest(data):
    return sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def store(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def structured_template(stream):
    """Fingerprint instructions with immediate/displacement values and register choices masked."""
    ops = []
    it = iter(wire.symbols(stream))
    for w in it:
        if w == wire.BLOCK:
            next(it)
            ops.append([wire.BLOCK])
        elif w == wire.COMMIT or 1 <= w <= len(wire.NAMES):
            ops.append([w])
        elif w in (wire.MEM8, wire.MEM32, wire.MEM64):
            base, index, scale = next(it), next(it), next(it)
            if not wire.BASE <= base < wire.BASE + 16:
                raise ValueError("invalid template base")
            ops[-1].extend([w, int(index != wire.NONE), scale])
            while next(it) >= wire.MORE:
                pass
        elif w == wire.IMM:
            ops[-1].append(w)
            while next(it) >= wire.MORE:
                pass
        elif wire.REG32 <= w < wire.REG64 + 16:
            ops[-1].append(wire.REG32 if w < wire.REG64 else wire.REG64)
        elif wire.HANDLE < w <= wire.HANDLE + wire.MAX_BLOCK:
            ops[-1].append(wire.HANDLE)
        elif w in (wire.CL, wire.REGION + 1, wire.REGION + 2, wire.REGION + 3):
            ops[-1].append(w)
        else:
            raise ValueError("invalid template symbol")
    return tuple(tuple(op) for op in ops)


def representations(row, root=ROOT, tokenizer=None):
    """Load exact payloads, plus optional pinned assembly tokenizer IDs (no BOS/EOS)."""
    source, stream, image = [(root / row["files"][key]).read_bytes()
                             for key in ("assembly", "abi", "machine_code")]
    for key, raw in zip(("assembly", "abi", "machine_code"), (source, stream, image)):
        if digest(raw) != row["sha256"][key]:
            raise ValueError(f"{row['id']} digest mismatch for {key}")
    assembly = source.decode("ascii")
    result = {"assembly": assembly, "raw_byte_ids": list(image),
              "byte_model_ids": [BYTE_OFFSET + b for b in image],
              "native_model_ids": wire.model_ids(stream)}
    if tokenizer is not None:
        ids = tokenizer.encode(assembly, add_special_tokens=False).ids
        if row.get("source_tokens") is not None and len(ids) != row["source_tokens"]:
            raise ValueError(f"{row['id']} tokenizer count differs from recorded verification")
        result["assembly_ids"] = ids
    return result


def normalized_family(family):
    key = family.lower().strip().replace("-", "_").replace(" ", "_")
    return FAMILY_ALIASES.get(key, key)


def status(v):
    if not v.get("assembly_ok"):
        return "assembly_failed"
    if not v.get("execution_ok"):
        return "execution_unverified_or_failed"
    if not v.get("binary_equivalent") or not v.get("frame_equivalent"):
        return "equivalence_unverified_or_failed"
    if v.get("functional_pass") is True:
        if all(v.get("abi", {}).get(tape, {}).get("oracle") is True for tape in ("idle", "active")):
            return "behavior_verified"
        return "behavior_unverified"
    return "behavior_failed" if v.get("functional_pass") is False else "behavior_unverified"


def build(root, encoder=None, tokenizer=None):
    root = root.resolve()
    encoder = encoder or root / "target/release/reflex-encode"
    rows, templates, attempts = [], {}, []
    for verification in sorted((root / "artifacts").glob("*/verification.json")):
        v = read_json(verification)
        directory = verification.parent
        paths = {key: directory / filename for key, filename in
                 [("assembly", "source.uasm"), ("abi", "program.rabi"), ("machine_code", "program.bin")]}
        if directory.name != v["id"]:
            raise ValueError(f"mismatched id at {verification}")
        tier = status(v)
        paired = "abi_error" not in v and all(p.is_file() for p in paths.values())
        attempts.append({"id": v["id"], "origin": v["origin"], "status": tier, "paired": paired,
                         "verification": str(verification.relative_to(root))})
        if not paired:
            continue
        data = {k: p.read_bytes() for k, p in paths.items()}
        stream = data["abi"]
        if convert(data["assembly"].decode("ascii")) != stream:
            raise ValueError(f"saved ABI differs from offline conversion for {v['id']}")
        if digest(data["assembly"]) != v["source_sha256"]:
            raise ValueError(f"source differs from evaluated file for {v['id']}")
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "program.bin"
            subprocess.run([encoder, paths["abi"], image], check=True, capture_output=True)
            if image.read_bytes() != data["machine_code"]:
                raise ValueError(f"saved native image differs from re-encoding for {v['id']}")
        if v["binary_equivalent"] and (directory / "upstream.bin").read_bytes() + b"\x0f\x0b" != data["machine_code"]:
            raise ValueError(f"upstream image differs from verification for {v['id']}")
        templates[v["id"]] = template = structured_template(stream)
        if wire.from_symbols(wire.symbols(stream)) != stream:
            raise ValueError(f"symbol round-trip failed for {v['id']}")
        rows.append({
            **{key: v[key] for key in ("id", "family", "origin", "request", "functional_pass",
                                       "assembly_ok", "execution_ok", "binary_equivalent", "source_tokens")},
            "generation": v.get("generation"), "verification": str(verification.relative_to(root)),
            "provenance": ({"repository": "alesha-pro/llm.asm", "revision": UPSTREAM_REVISION,
                            "path": "06-zero-app-os/apps160/" + v["id"] + ".uasm", "license": "MIT"}
                           if v["origin"] == "upstream" else
                           {"model": "alesha-pro/I-Deleted-Linux-ZeroApp-2B", "revision": MODEL_REVISION,
                            "generation_record": v.get("generation")} if v["origin"] == "model" else
                           {"source": "benchmark.py", "kind": "hand-authored deterministic oracle"}),
            "normalized_family": normalized_family(v["family"]),
            "status": tier, "verified_supervision": tier == "behavior_verified",
            "source_tokens": v["source_tokens"], "native_symbols": len(wire.symbols(stream)),
            "machine_bytes": len(data["machine_code"]), "abi_bytes": len(stream),
            "files": {key: str(path.relative_to(root)) for key, path in paths.items()},
            "sha256": {key: digest(value) for key, value in data.items()},
            "template_sha256": digest(b"".join(wire.pack(op) + struct.pack("<H", 65535) for op in template)),
        })
    generated_lines, generated_overlap = {}, []
    evaluated = {a["id"] for a in attempts}
    for path in sorted((root / "results/generations").glob("*.json")):
        generated = read_json(path)
        generation_id = "generated_" + generated["id"]
        if generated.get("source"):
            generated_lines[generation_id] = generated["source"].splitlines()
        if generation_id not in evaluated:
            attempts.append({"id": generation_id, "origin": "model", "paired": False,
                             "status": "awaiting_verification", "generation": str(path.relative_to(root))})
    for (a, first), (b, second) in combinations(generated_lines.items(), 2):
        shortest = min(len(first), len(second))
        common = next((i for i in range(shortest) if first[i] != second[i]), shortest)
        similarity = SequenceMatcher(None, first, second, autojunk=False).ratio()
        if shortest >= 4 and (common >= .8 * shortest or similarity >= .85):
            generated_overlap.append({"a": a, "b": b, "identical_source_lines": first == second,
                                      "matching_prefix_lines": common, "matching_line_similarity": round(similarity, 4),
                                      "line_counts": [len(first), len(second)]})
    if not rows:
        raise ValueError("no paired artifacts available")

    # A connected component is indivisible across splits (including transitive matches).
    groups = {r["id"]: {r["id"]} for r in rows}
    duplicates, similar = [], []
    for a, b in combinations(rows, 2):
        reasons = [key for key in ("assembly", "abi", "machine_code") if a["sha256"][key] == b["sha256"][key]]
        if a["template_sha256"] == b["template_sha256"]:
            reasons.append("operand_masked_template")
        ta, tb = templates[a["id"]], templates[b["id"]]
        score = 0
        if min(len(ta), len(tb)) >= 8 and min(len(ta), len(tb)) / max(len(ta), len(tb)) >= .74:
            score = SequenceMatcher(None, ta, tb, autojunk=False).ratio()
        if score >= .85:
            similar.append({"a": a["id"], "b": b["id"], "instruction_sequence_similarity": round(score, 4)})
        if reasons:
            duplicates.append({"a": a["id"], "b": b["id"], "matching": reasons})
        if reasons or score >= .85 or a["normalized_family"] == b["normalized_family"]:
            group = groups[a["id"]] | groups[b["id"]]
            groups.update({i: group for i in group})

    components = sorted(set(tuple(sorted(group)) for group in groups.values()))
    if len(components) < len(SPLITS):
        raise ValueError("fewer than four independent components; cannot make all requested splits")
    by_id = {r["id"]: r for r in rows}
    # Stable named family anchors keep regeneration independent of row/path order.
    anchors = [("held_out_family", "fractal"), ("test", "snake"), ("validation", "sand")]
    destination = {}
    for split, anchor in anchors:
        remaining = [g for g in components if g not in destination]
        verified = [g for g in remaining if any(by_id[i]["verified_supervision"] for i in g)]
        candidates = verified or remaining
        component = next((g for g in candidates if any(by_id[i]["normalized_family"] == anchor for i in g)), candidates[0])
        destination[component] = split
    # Reserve one independently authored game/mechanism in the family holdout as well.
    # Upstream published fixtures may have been seen by the pretrained checkpoint.
    if len(components) >= 6:
        extra = next((g for g in components if g not in destination and "synthetic_parity" in g), None)
        if extra is not None:
            destination[extra] = "held_out_family"
    for component in components:
        split = destination.get(component, "train")
        for i in component:
            by_id[i].update(split=split, component=component[0])
    for row in rows:
        representations(row, root, tokenizer)
    out = root / "dataset"
    out.mkdir(exist_ok=True)
    (out / "manifest.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    stats = {
        "attempts": attempts, "paired": len(rows), "total_attempts": len(attempts), "groups": len(components),
        "status_counts": dict(Counter(a["status"] for a in attempts)),
        "paired_status_counts": dict(Counter(r["status"] for r in rows)),
        "splits": {s: [r["id"] for r in rows if r["split"] == s] for s in SPLITS},
        "verified_per_split": {s: sum(r["verified_supervision"] for r in rows if r["split"] == s) for s in SPLITS},
        "exact_duplicates": duplicates, "similar_templates": similar,
        "raw_generation_source_overlap": generated_overlap,
        "distinct_machine_images": len({r["sha256"]["machine_code"] for r in rows}),
        "distinct_canonical_streams": len({r["sha256"]["abi"] for r in rows}),
        "original_model_revision": MODEL_REVISION, "native_model_offset": NATIVE_OFFSET, "byte_model_offset": BYTE_OFFSET,
    }
    store(out / "STATS.json", stats)
    return rows, stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--tokenizer", type=Path, help="optionally verify assembly IDs with the pinned tokenizer.json")
    p.add_argument("--encoder", type=Path, help="override path to built Rust encoder")
    args = p.parse_args()
    tokenizer = None
    if args.tokenizer:
        from tokenizers import Tokenizer
        if digest(args.tokenizer.read_bytes()) != TOKENIZER_SHA256:
            raise ValueError("tokenizer.json digest differs from pinned release")
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
    rows, stats = build(args.root, args.encoder, tokenizer)
    print(f"{stats['paired']}/{stats['total_attempts']} attempts paired, {stats['groups']} independent groups")
