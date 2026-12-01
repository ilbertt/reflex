import json
from pathlib import Path
import sys

import pytest

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import expand


def test_frozen_exclusions_and_template_membership():
    base=expand.load(HERE/"dataset/verified.jsonl")
    challenge=expand.load(HERE/"dataset/challenge.jsonl")
    added=expand.load(HERE/"dataset/expansion.jsonl")
    protected=base+challenge
    train={r["id"]:r for r in base if r["split"]=="train"}
    reserved_shapes={expand.shape(r["assembly"]) for r in protected if r["split"]!="train"}
    assert len(added)==80==len({r["behavior_sha256"] for r in added})
    for key in ("id","prompt","code_sha256","source_sha256"):
        assert not {r[key] for r in protected}.intersection(r[key] for r in added)
    reserved={expand.semantic_key(r["oracle"]) for r in protected}
    for r in added:
        parent=train[r["parent_training_id"]]
        assert r["split"]=="train"
        assert (r["template"],r["template_group"])==(parent["template"],parent["template_group"])
        assert expand.shape(r["assembly"]) not in reserved_shapes
        assert expand.semantic_key(r["oracle"]) not in reserved
        assert all(r["verification"][arm]["functional_pass"] for arm in ("original","abi"))


def test_materialized_combination_preserves_original_bytes(tmp_path):
    dest=tmp_path/"combined.jsonl"
    base=HERE/"dataset/verified.jsonl"
    extra=HERE/"dataset/expansion.jsonl"
    result=expand.combine(base,extra,dest)
    assert dest.read_bytes()==base.read_bytes()+extra.read_bytes()
    assert result["combined_rows"]==440


def test_refuse_mutated_original(tmp_path):
    original=tmp_path/"original.jsonl"
    original.write_text("{}\n")
    with pytest.raises(ValueError,match="verified manifests"):
        expand.combine(original,HERE/"dataset/expansion.jsonl",tmp_path/"combined.jsonl")


def test_commutative_challenge_alias():
    rows=expand.load(HERE/"dataset/challenge.jsonl")+expand.load(HERE/"dataset/verified.jsonl")
    by_id={r["id"]:r for r in rows}
    a,b=by_id["challenge.clock_bits"],by_id["word_calculator.xor.bits.tickB"]
    assert a["code_sha256"]!=b["code_sha256"]
    assert expand.semantic_key(a["oracle"])==expand.semantic_key(b["oracle"])
