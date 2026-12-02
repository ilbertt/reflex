import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from practice import MASK, designs, expected, verify
from audit_overlap import FROZEN, signatures


def test_frozen_design_and_hashes():
    path=HERE/"practice.jsonl"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==FROZEN
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows)==96 and {r["split"] for r in rows}=={"train"}
    for generated,saved in zip(designs(),rows,strict=True):
        assert all(data==saved[key] for key,data in generated.items())
        assert hashlib.sha256(bytes.fromhex(saved["code_hex"])).hexdigest()==saved["code_sha256"]


def test_hidden_initial_state_and_both_predicate_paths():
    spec=dict(family="sample_change",first="difference",second="repeat")
    assert expected(spec,4,9,7,4,0)==(MASK-1,4,MASK-1,4)
    assert expected(spec,3,9,7,4,0)==(7,3,7,4)
    spec=dict(family="compare",first="less",second="eighth")
    assert expected(spec,MASK,3,7,4,0)==(7,4,1,MASK>>3)
    assert expected(spec,3,MASK,7,4,0)==(7,4,0,MASK)


def test_every_schema_works_with_another_tape_and_rejects_an_early_return():
    rows=[json.loads(line) for line in (HERE/"practice.jsonl").read_text().splitlines()]
    for family in {r["family"] for r in rows}:
        row=next(r for r in rows if r["family"]==family)
        assert verify(row,bytes.fromhex(row["code_hex"]),seed=83)["functional_pass"]
        assert not verify(row,bytes.fromhex("31c0cd80"),seed=83)["functional_pass"]


def test_overlap_rejects_cosmetic_operand_changes():
    x=signatures({"code_sha256":"a","native":[64,513,1,80,114,258,37,65],"prompt":"first"})
    y=signatures({"code_sha256":"b","native":[64,513,1,82,114,444,258,37,65],"prompt":"second"})
    assert x["machine"]!=y["machine"] and x["typed_shape"]==y["typed_shape"]
    assert x["opcode_sequence"]==y["opcode_sequence"]
