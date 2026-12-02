"""Semantic controls for the supplementary, training-split-only intervention."""
from pathlib import Path
import importlib.util
import json
import pytest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("reflex_coverage",HERE/"experiment.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def test_manifest_balanced_and_disjoint():
    plan=json.loads((HERE/"manifest.json").read_text())
    assert plan["source_train_rows"]==632 and plan["train_slots"]==576 and plan["common_slots"]==536
    changes=plan["replacements"]
    assert len({r["support"] for r in changes})==len({r["absent"] for r in changes})==len({r["slot"] for r in changes})==40
    a,b=({r[k] for r in changes} for k in ("support","absent"))
    assert not a&b
    assert all(s.startswith("v3.delay_display.") for s in a)
    assert all(s.startswith(("v3.event_bank.","v3.raster_filter.")) for s in b)
    for k in ("probe_ids","validation_only_ids","calibration_common_ids"):
        assert not set(plan[k])&(a|b)
    assert all(q.startswith("v3.delay_display.delta.") for q in plan["probe_ids"])

def test_trigger_uses_matching_validation_failures(tmp_path):
    module.save(tmp_path/"selection.json",{"live_model":"progressive-42"})
    (tmp_path/"validation").mkdir()
    def cases(name,vals):
        (tmp_path/"validation"/(name+"-1000.jsonl")).write_bytes(module.encode([
            dict(id=str(i),cohort=group,split="validation",passed=passed) for i,(group,passed) in enumerate(vals)]))
    rows=[("unfamiliar",True),("composition",True),("familiar",False)]
    cases("progressive-42",rows);cases("assembly-42",rows)
    assert module.eligibility(tmp_path)["shared_validation_failure_ids"]==["2"]
    cases("assembly-42",[(k,True) for k,_ in rows])
    assert not module.eligibility(tmp_path)["triggered"]
    cases("progressive-42",[("unfamiliar",False),("composition",True),("familiar",True)])
    assert module.eligibility(tmp_path)["incomplete_novelty_ids"]==["0"]
    with pytest.raises(ValueError):
        module.derive([dict(split="test")]*632)
