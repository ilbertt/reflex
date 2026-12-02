import sys
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from fields import V1, compatible, field, first_difference, legal_trace
from analyze import adjacent_duplicate_commands, structure
from teacher_forced import asm_fields, summarize, score


def test_wire_categories_and_shape_guard():
    words=[64,513,1,80,112,133,160,161,384,258,2,80,114,510,259,23,514,64,514,37,65]
    assert legal_trace(words)
    assert [field(words,i) for i in (0,1,2,3,4,5,6,7,8,9,10,12,13,14,16,18,20)] == [
        "block","block_definition","operation","register","memory_width","address_base","address_index",
        "address_scale","displacement_digit","displacement_digit","operation","immediate_marker",
        "immediate_digit","immediate_digit","branch_reference","block_definition","commit"]
    other=words.copy()
    other[8]=257
    assert not compatible(words, other, 8)
    other[8]=390
    assert compatible(words,other,8)
    assert first_difference(words,other)==8
    other=words.copy()
    other[16]=515
    assert compatible(words,other,16)
    assert not compatible(other,words,16)
    assert not compatible(words,words,18)
    assert first_difference(words,words) is None
    assert first_difference(words,words[:-1])==len(words)-1


def test_static_alignment_and_duplicate_count():
    gold=[64,513,11,80,37,65]
    repeated=[64,513,11,80,11,80,37,65]
    assert structure(gold,repeated)=={"extra_ops_emitted":1}
    assert adjacent_duplicate_commands(repeated)==1
    assert adjacent_duplicate_commands([64,513,11,80,11,81,37,65])==0
    assert structure(repeated,gold)=={"original_ops_omitted":1}


def test_lexical_fields_and_accuracy():
    text="a: mov eax,[r15+8]\njmp a"
    assert asm_fields(text,[(0,1),(3,6),(7,10),(10,12),(12,15),(16,17),(19,22),(23,24)])==[
        "block_definition","operation","register","syntax","register","number","operation","branch_reference"]
    rows=[dict(raw=[3,9],gold=[3,4],fields=["operation","eos"],nll=[1.0,2.0])]
    result=summarize(rows,"raw")
    assert result["fields"]["operation"]["correct"]==1
    assert result["fields"]["eos"]["correct"]==0 and result["first_error"]=={"eos":1}


def test_teacher_forced_predictions_match_first_generation_and_loss(tmp_path):
    import torch
    from modeling import Engine,Settings
    from importlib.util import module_from_spec,spec_from_file_location
    spec=spec_from_file_location("tiny_model_fixture",V1/"tests/test_modeling.py")
    fixture=module_from_spec(spec)
    spec.loader.exec_module(fixture)
    fixture.tiny_checkpoint(tmp_path,"qwen")
    row={"id":"probe","family":"test","prompt":"ret","native":[64,513,22,65],"assembly":"ret\n"}
    for arm in ("native","assembly"):
        e=Engine(tmp_path,Settings(arm),device="cpu").prepare_inference()
        with torch.no_grad():
            loss,count=e.loss([e.training_example(row)])
        actual=score(e,row)
        assert len(actual["fields"])==len(actual["gold"])==len(actual["raw"])==count
        assert abs(sum(actual["nll"])/count-float(loss))<1e-5
        if arm=="native":
            assert actual["constrained"][0]==64
            assert len(actual["constrained"])==count-1


def test_archived_teacher_evidence():
    from evaluate import read_corpus
    data=HERE/"teacher-results"
    original={r["id"]:r for r in read_corpus(V1/"dataset/verified.jsonl") if r["split"]=="validation"}
    for arm in ("native","assembly"):
        rows=read_corpus(data/f"{arm}.jsonl")
        aggregates=json.loads((data/f"{arm}.json").read_text())
        assert len(rows)==len(original)==39
        assert {r["id"] for r in rows}==set(original)
        assert summarize(rows,"raw")==aggregates["raw"]
        if arm=="native":
            assert summarize(rows,"constrained")==aggregates["grammar"]
            free={r["id"]:r for r in read_corpus(V1/"results/step400-native.jsonl")}
            for row in rows:
                target=original[row["id"]]["native"]
                assert target==row["gold"][:-1]
                assert first_difference(target, row["constrained"])==first_difference(target,free[row["id"]]["ids"])
