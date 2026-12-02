"""Split, reference, observable-behavior and negative-control invariants."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from data.benchmark import V1, verify
from data.build import scoring_fingerprint, structural


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_group_and_executable_exclusion():
    dataset = rows(HERE/"verified.jsonl")
    assert len({r["id"] for r in dataset}) == len(dataset)
    assert len({r["code_hex"] for r in dataset}) == len(dataset)
    for group in ("template", "template_group"):
        splits = defaultdict(set)
        for r in dataset:
            splits[r[group]].add(r["split"])
        assert all(len(s) == 1 for s in splits.values())
    shape_splits = defaultdict(set)
    for r in dataset:
        shape_splits[structural(r["assembly"])].add(r["split"])
    assert all(len(s)==1 for s in shape_splits.values())
    families = {r["family"] for r in dataset if r["split"]=="held_out_family"}
    assert families == {"ring_recorder","key_history"}
    assert not families.intersection(r["family"] for r in dataset if r["split"]!="held_out_family")


def test_all_evaluation_targets_new_to_v1():
    dataset = rows(HERE/"verified.jsonl")
    historical = [r for file in ("verified","expansion","challenge","blind")
                  for r in rows(V1/"dataset"/(file+".jsonl"))]
    reserved = [r for r in dataset if r["split"] != "train"]
    for key in ("id","prompt","native","code_hex"):
        assert {repr(r[key]) for r in reserved}.isdisjoint(repr(r[key]) for r in historical)
    assert {structural(r["assembly"]) for r in reserved}.isdisjoint(structural(r["assembly"]) for r in historical)
    assert [r for r in dataset if not r["id"].startswith("v2.")] == [r for r in historical if r["split"]=="train"]


def test_functional_tapes_distinguish_all_expanded_programs():
    fresh = [r for r in rows(HERE/"verified.jsonl") if r["id"].startswith("v2.")]
    for hidden in (False,True):
        assert len({scoring_fingerprint(r,hidden) for r in fresh}) == len(fresh)
    # A fully linkable legal application with plausible output can still compute
    # the wrong program. Require rejection on fresh externally chosen input seeds.
    by_id = {r["id"]:r for r in fresh}
    for pair in json.loads((HERE/"manifest.json").read_text())["wrong_law_controls"].values():
        target = by_id[pair["target"]]
        assert verify(target,bytes.fromhex(target["code_hex"]),seed=727991)["functional_pass"]
        assert not verify(target,bytes.fromhex(by_id[pair["substitution"]]["code_hex"]),seed=727991)["functional_pass"]


def test_edit_cohort_excludes_all_previously_trained_targets():
    old_edits = rows(V1/"dataset"/"edits.jsonl")
    edits = rows(HERE/"modifications.jsonl")
    assert len(edits)==12 and all(r["verified"] and r["split"]=="test" for r in edits)
    assert {tuple(r["native"]) for r in edits}.isdisjoint(tuple(r["native"]) for r in old_edits)
    assert {r["prompt"] for r in edits}.isdisjoint(r["prompt"] for r in old_edits)
    for filename,checksum in json.loads((HERE/"manifest.json").read_text())["sha256"].items():
        assert hashlib.sha256((HERE/filename).read_bytes()).hexdigest()==checksum
