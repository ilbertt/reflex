import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location("reflex_v2_metrics_test",ROOT/"metrics.py")
metrics=importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)


def save(path, data, jsonl=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("".join(json.dumps(r)+"\n" for r in data) if jsonl else json.dumps(data))


def event(row, arm, correct, trial=0):
    return {k:row[k] for k in ("id","prompt","family","split")} | dict(
        arm=arm,ids=[64,513,37,65],trial=trial,functional_pass=correct,encoded=True,
        valid_abi=True if arm=="native" else None,batch_index=0,batch_size=1,
        batch_passes=4,passes=4,measured_batch_forward_calls=4,generation_s=0.1,
        category="pass" if correct else "execution_failure",construction_ns=8,prompt_to_image_s=.2)


def test_metrics_join_unmatched_groups_validation_precedence_and_no_completed_demos(tmp_path):
    results=tmp_path/"results"
    corpus=tmp_path/"corpus.jsonl"
    rows=[dict(id=str(i),prompt="task "+str(i),family="meter",split="test",
               template="lawA" if i<2 else "lawB",template_group="g1" if i<2 else "g2") for i in range(3)]
    save(corpus,rows,True)
    save(results/"selection.json",{"winner":"direct-42-1000","matched_assembly":"assembly-42-1000",
                                   "matched_native":"direct-42-1000"})
    save(results/"validation"/"direct.summary.json",{"cohorts":{"validation":{"greedy_passed":9}}})
    save(results/"validation-frozen"/"direct.summary.json",{"cohorts":{"validation":{"greedy_passed":2}}})
    save(results/"final"/"direct-42-1000.jsonl",[event(r,"native",n in (0,1)) for n,r in enumerate(rows)],True)
    save(results/"final"/"assembly-42-1000.jsonl",[event(rows[0],"assembly",False),event(rows[2],"assembly",True)],True)
    save(results/"latency"/"direct.jsonl",[event(rows[0],"native",False),event(rows[0],"native",True,1)],True)
    save(results/"demos"/"miss"/"verification.json",{"id":"0","split":"test","functional_pass":False,"error":"wrong behavior"})
    save(results/"training"/"deep"/"direct.json",dict(method="direct",training_s=1.,history=[
        dict(step=1,target_tokens=4,padded_input_tokens=10,loss=2.),dict(step=2,target_tokens=8,padded_input_tokens=16,loss=5.)]))
    data=metrics.aggregate(results,corpus)
    assert data["validation"]["direct"]["cohorts"]["validation"]["greedy_passed"]==2
    panel=data["final"]["direct-42-1000"]["cohorts"]["test"]
    assert panel["greedy_passed"]==2 and panel["by_template"]["macro_rate"]==.5
    assert panel["by_family"]["macro_rate"]==2/3 and panel["by_split_group"]["groups_with_all_pass"]==1
    assert data["final"]["assembly-42-1000"]["cohorts"]["test"]["coverage"]["missing_ids"]==["1"]
    pair=next(r for r in data["paired_greedy"] if r["left"]=="direct-42-1000" and r["right"]=="assembly-42-1000")
    test=pair["cohorts"]["test"]
    assert test["paired_tasks"]==2 and test["delta_fraction"]==0 and test["left_only_ids"]==["1"]
    assert test["left_fail_right_pass"]==test["left_pass_right_fail"]==1
    assert pair["cohorts"]["held_out_family"]["delta_fraction"] is None
    assert data["latency"]["direct"]["singleton"]
    assert data["latency"]["direct"]["cohorts"]["test"]["sampled_any_passed"]==1
    assert data["demos"]["miss"]["functional_pass"] is False
    assert data["training"]["deep/direct.json"]["training_loss_by_step"]["2"]["mean_token_loss"]==4.
    assert data["infrastructure"] is None and "infrastructure.json" in data["missing_artifacts"]
    assert "pretrained" in data["missing_expected_final_models"]


def test_missing_and_duplicate_evidence(tmp_path):
    row=dict(id="id",prompt="task",family="meter",split="held_out_family",template="law",template_group="g")
    save(tmp_path/"data.jsonl",[row],True)
    missing=metrics.aggregate(tmp_path/"empty",tmp_path/"data.jsonl")
    assert missing["final"]=={} and missing["selection"] is None and not missing["demos"]
    engine=event(row,"native",False)
    p=tmp_path/"results"/"final"/"native.jsonl"
    save(p,[engine,engine],True)
    with pytest.raises(ValueError,match="duplicate trial"):
        metrics.aggregate(tmp_path/"results",tmp_path/"data.jsonl")
