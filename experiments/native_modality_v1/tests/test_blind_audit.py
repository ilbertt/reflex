import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from blind_audit import FROZEN_DESIGN, design_hash
from evaluate import execute


def test_locked_audit_routing_and_negatives():
    rows = [json.loads(s) for s in (ROOT/"dataset/blind.jsonl").read_text().splitlines()]
    assert len(rows) == len({row["id"] for row in rows}) == 8
    assert design_hash() == FROZEN_DESIGN
    for row in rows:
        assert row["design_sha256"] == FROZEN_DESIGN
        assert not row["machine_hash_overlaps"]
        for arm, result in (("assembly",{"source":row["assembly"]}),("native",{"ids":row["native"]})):
            rec = execute(row,dict(**result,stop_reason="commit"),arm,hidden=True)
            assert rec["category"] == "pass" and rec["frames"] == 20
            assert rec["reference_bytes_equal"]
        no_op = execute(row,dict(ids=[64,513,6,80,80,37,65],stop_reason="commit"),"native",hidden=True)
        assert no_op["encoded"] and no_op["category"] == "wrong_behavior"
