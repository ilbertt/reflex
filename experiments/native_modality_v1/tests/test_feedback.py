import json
from pathlib import Path
import sys

import pytest

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import feedback
import wire


@pytest.fixture(scope="module")
def train():
    return feedback.read_train_corpus(HERE/"dataset/verified.jsonl")


def event(ref, words, index, *, success=True, stop="commit"):
    return dict(id=ref["id"],family=ref["family"],split="train",prompt=ref["prompt"],
                arm="native",ids=words,functional_pass=success,stop_reason=stop,attempt=index)


def get_events(tmp_path,train,items):
    log=tmp_path/"train.jsonl"
    log.write_text("".join(json.dumps(item)+"\n" for item in items))
    return feedback.read_attempts([log],train)


def test_accept_actual_alternative_and_correct_failed_prompt(tmp_path,train):
    a,b=list(train.values())[:2]
    # A numerical NOP after the block handle preserves behavior while changing
    # the executable. This fixture tests the verifier, never enters the dataset.
    alternative=a["native"][:2]+[wire.OPS["nop"]]+a["native"][2:]
    events=get_events(tmp_path,train,[event(a,alternative,0),event(a,alternative,1),
                                     event(a,a["native"],2),event(b,[],3),
                                     event(b,[],4,success=False,stop="length")])
    rows,summary=feedback.build(train,events,feedback.Limits(alternatives_only=True))
    assert [r["replay_kind"] for r in rows]==["sampled_alternative","reference_correction"]
    assert rows[0]["native"]==alternative and rows[0]["code_sha256"]!=a["code_sha256"]
    assert rows[0]["assembly"]=="" and rows[1]["assembly"]==b["assembly"]
    assert rows[1]["native"]==b["native"] and rows[1]["evidence"]["failed_attempts"]==2
    assert summary["diagnostics"]["claimed_success_rejected"]==1
    assert summary["diagnostics"]["duplicate_positive_target"]==1
    assert all(r["verification"]["frames"]==24 for r in rows)


@pytest.mark.parametrize("change",[{"split":"test"},{"id":"unknown"},
                                  {"prompt":"nearby paraphrase"},{"family":"other"},{"arm":"assembly"}])
def test_no_mixed_or_relabelled_splits(tmp_path,train,change):
    row=next(iter(train.values()))
    sample=event(row,row["native"],1)
    with pytest.raises(ValueError):
        get_events(tmp_path,train,[sample,dict(sample,**change)])


def test_duplicate_attempt_cannot_trigger_repeated_correction(tmp_path,train):
    row=next(iter(train.values()))
    broken=event(row,[wire.COMMIT],0,success=False)
    samples=get_events(tmp_path,train,[broken,broken])
    rows,summary=feedback.build(train,samples)
    assert not rows and summary["unique_attempts"]==1


def test_caps_and_repeated_targets(tmp_path,train):
    a,b=list(train.values())[:2]
    samples=get_events(tmp_path,train,[event(a,a["native"],0),event(a,a["native"],1),
                                      event(b,b["native"],2)])
    rows,_=feedback.build(train,samples,feedback.Limits(positives=2,deduplicate=False))
    assert len(rows)==2
    rows,_=feedback.build(train,samples,feedback.Limits(positives=3,per_prompt=1,deduplicate=False))
    assert len(rows)==2 and len({r["id"] for r in rows})==2


def test_false_original_pass_cannot_survive_execution(tmp_path,train):
    row=next(iter(train.values()))
    blank=[wire.BLOCK,wire.HANDLE+1,wire.OPS["xor"],wire.REG32,wire.REG32,wire.OPS["yield"],wire.COMMIT]
    samples=get_events(tmp_path,train,[event(row,blank,0)])
    rows,summary=feedback.build(train,samples)
    assert not rows and summary["diagnostics"]["claimed_success_rejected"]==1
