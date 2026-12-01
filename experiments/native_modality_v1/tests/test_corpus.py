import hashlib
import json
from pathlib import Path
import sys

import pytest

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import corpus


@pytest.fixture(scope="module")
def rows():
    return [json.loads(line) for line in (HERE/"dataset/verified.jsonl").read_text().splitlines()]


def test_splits_and_aliases(rows):
    assert len(rows)==len({r["id"] for r in rows})==len({r["code_sha256"] for r in rows})
    assert {r["split"] for r in rows}=={"train","validation","test","held_out_family"}
    for column in ("template","template_group","source_sha256","prompt"):
        groups={}
        for r in rows:
            assert groups.setdefault(r[column],r["split"])==r["split"]
    held={r["family"] for r in rows if r["split"]=="held_out_family"}
    assert held and not held.intersection(r["family"] for r in rows if r["split"]!="held_out_family")


def test_all_rows_have_verified_paths(rows):
    for row in rows:
        assert row["native"]==corpus.wire.symbols(corpus.convert(row["assembly"]))
        assert hashlib.sha256(bytes.fromhex(row["code_hex"])).hexdigest()==row["code_sha256"]
        assert hashlib.sha256(row["assembly"].encode()).hexdigest()==row["source_sha256"]
        for side in ("original","abi"):
            assert row["verification"][side]=={"functional_pass":True,"frames":16}


@pytest.mark.parametrize("family",["word_calculator","sample_reducer","event_counter","rail_simulation",
                                   "math_tile","catch_game","reaction_game"])
def test_oracles_reject_wrong_but_runnable_programs(rows,family):
    row=next(r for r in rows if r["family"]==family)
    for field in ("upstream_code_hex","code_hex"):
        result=corpus.verify(row,bytes.fromhex(row[field]))
        assert result["functional_pass"] and result["frames"]==16
    assert not corpus.verify(row,bytes.fromhex("31c0cd80"))["functional_pass"]
    assert not corpus.verify(row,bytes.fromhex("ebfe"))["functional_pass"]


def test_scratch_is_private_and_available(rows):
    row=next(r for r in rows if r["family"]=="word_calculator")
    asm=row["assembly"].replace("mov rbp,0x10100000","mov rbp,0x10100000\nmov dword [rbp+65532],7")
    assert corpus.verify(row,corpus.assemble(asm))["functional_pass"]
    bad=asm.replace("rbp+65532","rbp+80")
    assert not corpus.verify(row,corpus.assemble(bad))["functional_pass"]


def test_public_hidden_independence(rows):
    spec=rows[0]["oracle"]
    public=list(corpus.tapes(spec,False))
    hidden=list(corpus.tapes(spec,True))
    assert public[0][0][:96] != hidden[0][0][:96]
    assert public[0][1] != hidden[0][1]
