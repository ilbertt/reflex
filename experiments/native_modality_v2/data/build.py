"""Rebuild the v2 corpus, including the independent edit and split manifests."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.benchmark import V1, expected, legacy, tapes, verify
from data.designs import designs
from edit_control import Edit, Fixture, PREFIX, WRITE, trial
from expand import shape

HERE = Path(__file__).resolve().parent
OLD = V1 / "dataset"


def load(name):
    return [json.loads(line) for line in (OLD / name).read_text().splitlines()]


def jsonl(rows):
    return "".join(json.dumps(r,separators=(",",":")) + "\n" for r in rows)


def pretty(obj):
    return json.dumps(obj, indent=2) + "\n"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def verify_design(row):
    stream = legacy.convert(row["assembly"])
    code = legacy._encode(stream)
    original = legacy.assemble(row["assembly"])
    checks = {"abi":verify(row,code), "original":verify(row,original)}
    for arm, result in checks.items():
        if not result["functional_pass"]:
            raise RuntimeError(f"{row['id']} {arm} failed independent tests: {result}")
    if verify(row,bytes.fromhex("31c0cd80"))["functional_pass"]:
        raise RuntimeError(f"{row['id']} accepts a blank program")
    return dict(**row, native=legacy.wire.symbols(stream), code_hex=code.hex(), upstream_code_hex=original.hex(),
                code_sha256=digest(code), source_sha256=digest(row["assembly"].encode()),
                verification=checks, provenance="reflex-v2 procedural authored")


def mutations(rows):
    """Observed score for a sibling implementing another law on the same inputs."""
    examples = {}
    for row in rows:
        family = row["family"]
        if family in examples:
            continue
        spec = row["oracle"]
        for other in rows:
            # Ring-recorder siblings differ in channel, all other families in update law.
            if other["family"] != family or row["id"] == other["id"]:
                continue
            varied = "channel" if family == "ring_recorder" else "method"
            if spec[varied] == other["oracle"][varied]:
                continue
            same = {k:v for k,v in spec.items() if k != varied}
            if any(other["oracle"].get(k) != v for k,v in same.items()):
                continue
            result = verify(row, bytes.fromhex(other["code_hex"]))
            if result["functional_pass"]:
                raise RuntimeError(f"{row['id']} accepted sibling {other['id']}")
            examples[family] = dict(target=row["id"], substitution=other["id"], outcome=result)
            break
    if len(examples) != len({r["family"] for r in rows}):
        raise RuntimeError("missing mutation control")
    return examples


def structural(assembly):
    """Map label names, registers, and immediate magnitudes to their typed roles."""
    labels = set(re.findall(r"^([a-zA-Z_]\w*):", assembly, re.M))
    lines = []
    for line in shape(assembly).strip().splitlines():
        for label in sorted(labels):
            line = re.sub(r"\b" + re.escape(label) + r"\b", "LABEL", line)
        line = re.sub(r"\b(e(?:ax|bx|cx|dx|si|di|bp|sp)|r\d+d)\b", "R32", line)
        line = re.sub(r"\b(r(?:ax|bx|cx|dx|si|di|bp|sp)|r\d+)\b", "R64", line)
        lines.append(line)
    return tuple(lines)


def fingerprint(row):
    h = hashlib.sha256()
    rng = random.Random(3491007)
    for level in (0,1,4,10,19,30,42,63,128,240,2**32-1):
        state = bytearray(rng.randbytes(96))
        pixels = bytearray(644)
        legacy.put(state,16,level)
        for _ in range(12):
            tick, keys = rng.getrandbits(32), rng.randrange(32)
            a, b = rng.getrandbits(32), rng.getrandbits(32)
            legacy.put(state, 0, a)
            legacy.put(state, 4, b)
            expected(row, state, pixels, tick, keys)
            h.update(state[:96])
            h.update(pixels[:644])
    return h.hexdigest()


def scoring_fingerprint(row, hidden):
    """Distinguish siblings on the actual inputs used for training feedback and scoring."""
    h = hashlib.sha256()
    for state, pixels, series in tapes(hidden,None):
        for tick, keys, a, b in series:
            legacy.put(state,0,a)
            legacy.put(state,4,b)
            expected(row,state,pixels,tick,keys)
            h.update(state[:96])
            h.update(pixels[:644])
    return h.hexdigest()


def manifest(rows, historical):
    groups = defaultdict(set)
    layouts = defaultdict(set)
    hashes = defaultdict(list)
    for row in rows:
        groups[row["template"]].add(row["split"])
        layouts[structural(row["assembly"])].add(row["split"])
        hashes[row["code_sha256"]].append(row["id"])
    if any(len(s) != 1 for s in [*groups.values(), *layouts.values(), *hashes.values()]):
        raise RuntimeError("a template, structural shape or executable image crosses groups")
    if len({r["prompt"] for r in rows}) != len(rows):
        raise RuntimeError("duplicate training or evaluation prompt")
    fresh = [r for r in rows if r["id"].startswith("v2.")]
    archived = {r["code_sha256"] for r in historical}
    old_shapes = {structural(r["assembly"]) for r in historical}
    old_prompts = {r["prompt"] for r in historical}
    if any(r["code_sha256"] in archived or structural(r["assembly"]) in old_shapes or r["prompt"] in old_prompts for r in fresh):
        raise RuntimeError("expanded corpus duplicates a v1 executable, prompt or normalized implementation")
    signatures = {r["id"]:fingerprint(r) for r in fresh}
    if len(set(signatures.values())) != len(fresh):
        repeated = [v for v in Counter(signatures.values()).items() if v[1] > 1]
        raise RuntimeError(f"collisions on the shared behavior probes: "
                           f"{[[k for k,v in signatures.items() if v==sig] for sig,_ in repeated]}")
    scoring_signatures = {}
    for name, hidden in (("training",False),("held_back",True)):
        by_signature = defaultdict(list)
        for r in fresh:
            by_signature[scoring_fingerprint(r,hidden)].append(r["id"])
        scoring_signatures[name] = dict(unique=len(by_signature),collisions=[v for v in by_signature.values() if len(v)>1])
    # Near matches are expected when problems share building blocks. Enumerate the nearest
    # training neighbor for every evaluation task, comparing normalized instruction sequences.
    by_shape = {structural(r["assembly"]):r["id"] for r in rows if r["split"] == "train"}
    nearest = {}
    for r in rows:
        if r["split"] != "train":
            current = structural(r["assembly"])
            score, task = max((SequenceMatcher(None, current, other, autojunk=False).ratio(), task)
                              for other,task in by_shape.items())
            nearest[r["id"]] = dict(training_id=task, sequence_similarity=round(score,4))
    control = mutations(fresh)
    return dict(splits=dict(Counter(r["split"] for r in rows)), families=dict(Counter(r["family"] for r in rows)),
                families_by_split={s:dict(Counter(r["family"] for r in rows if r["split"]==s))
                                   for s in ("train","validation","test","held_out_family")},
                templates=len(groups), typed_instruction_shapes=len(layouts), unique_images=len(hashes),
                retained_v1_training=len(rows)-len(fresh), new_images=len(fresh), new_templates=len({r["template"] for r in fresh}),
                unique_new_behavior_signatures=len(set(signatures.values())), checked_v1_images=len(archived),
                blank_program_passes=0, wrong_law_controls=control, scoring_tape_signatures=scoring_signatures, nearest_train=nearest,
                manifest=[dict(id=r["id"],split=r["split"],template=r["template"],image=r["code_sha256"]) for r in rows])


def modifications():
    # All requests are distinct from v1 and every write pair is new to its entire edit corpus.
    old = load("edits.jsonl")
    excluded = {tuple(r["native"]) for r in old}
    names = {0:"A",4:"B",16:"position",20:"velocity"}
    edits = []
    with tempfile.TemporaryDirectory() as tmp:
        fixture = Fixture(Path(tmp)/"edit.sqlite")
        for off, name in names.items():
            for value in (6,11,19):
                act = Edit(WRITE,off,value)
                request = f"Set {name} to {value}."
                rec = dict(id=f"v2.edit.{off}.{value}", split="test", family="arena_control", template="set_word",
                           request=request,prompt=PREFIX+request,target=act.as_dict(),native=act.words(),assembly="")
                if tuple(act.words()) in excluded or any(r["prompt"] == rec["prompt"] for r in old):
                    raise ValueError(f"duplicate edit {rec['id']}")
                outcome = trial(fixture,rec,rec["native"],"commit")
                if not outcome["functional_pass"]:
                    raise RuntimeError(f"invalid edit {rec['id']}")
                rec["verified"] = True
                edits.append(rec)
    return edits


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true",help="execute references and compare regenerated bytes with Git data")
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--out", type=Path, default=HERE)
    args = cli.parse_args()
    past = load("verified.jsonl") + load("expansion.jsonl")
    rows = [r for r in past if r["split"] == "train"]
    fresh = list(designs())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows.extend(pool.map(verify_design, fresh, chunksize=2))
    audit = manifest(rows,past + load("challenge.jsonl") + load("blind.jsonl"))
    files = {"verified.jsonl":jsonl(rows),"modifications.jsonl":jsonl(modifications())}
    audit["sha256"] = {name:digest(data.encode()) for name,data in files.items()}
    files["manifest.json"] = pretty(audit)
    for name,data in files.items():
        path = args.out / name
        if args.check:
            if path.read_bytes() != data.encode():
                raise ValueError(f"rebuilt bytes differ: {path}")
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data.encode())
    print(f"{len(rows)} programs, {audit['new_images']} new; {audit['splits']}",flush=True)


if __name__ == "__main__":
    main()
