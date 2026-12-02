import importlib.util
from pathlib import Path
import random
import sys

import pytest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
spec=importlib.util.spec_from_file_location("reflex_v2_test_hard_cases",HERE/"hard_cases.py")
hard=importlib.util.module_from_spec(spec)
spec.loader.exec_module(hard)


def attempt(row,trial,kind):
    correct=kind=="correct"
    words=row["native"] if correct else ([64] if kind=="invalid" else [64,513,6,80,80,37,65])
    return {k:row[k] for k in ("id","prompt","family","split")} | dict(
        arm="native",trial=trial,ids=words,stop_reason="length" if kind=="invalid" else "commit",
        functional_pass=correct)


def test_training_only_ranking_and_matched_replay():
    rows=[row for row in hard.read_rows(hard.V2/"data/verified.jsonl")
          if row["split"]=="train" and row["id"].startswith("v2.signal_meter.integrate.")][:4]
    assert len(rows)==4
    panel=[("wrong","correct"),("correct","wrong"),("wrong","wrong"),("invalid","correct")]
    events=[attempt(row,i,kind) for row,trials in zip(rows,panel,strict=True) for i,kind in enumerate(trials)]
    pools,summary,audit=hard.build(rows,events,seed=12,limit=2,copies=3)
    assert [r["id"] for r in summary["ranking"]]==[rows[i]["id"] for i in (2,0,1)]
    assert summary["random_ids"]==random.Random(12).sample(sorted(r["id"] for r in rows),2)
    assert summary["replay_rows"]=={"hard":6,"random":6}
    for arm,records in pools.items():
        ids=[r["id"] for r in records]
        assert all(ids.count(i)==3 for i in summary[arm+"_ids"])
        assert all(r["replay_kind"]=="reference_correction" and r["split"]=="train" for r in records)
    assert len(audit)==8 and all(a["independent_seed"] for a in audit)
    assert not next(a for a in audit if a["id"]==rows[3]["id"] and a["trial"]==0)["confirmed_behavior_failure"]
    assert all(check["result"]["functional_pass"] for check in summary["reference_checks"].values())
    with pytest.raises(ValueError,match="outside"):
        hard.build(rows,events+[dict(events[0],split="validation")],seed=12,limit=2,copies=3)
    with pytest.raises(ValueError,match="complete"):
        hard.build(rows,events[:-1],seed=12,limit=2,copies=3)


def test_no_wrong_behavior_yields_no_selected_corrections():
    row=next(row for row in hard.read_rows(hard.V2/"data/verified.jsonl") if row["id"].startswith("v2.") and row["split"]=="train")
    pools,summary,audit=hard.build([row],[attempt(row,0,"correct")],seed=5,limit=12,copies=8)
    assert not pools["hard"] and not pools["random"]
    assert summary["eligible_tasks"]==0 and audit[0]["public"]["functional_pass"]
