import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import paraphrase


def load(path):
    return list(map(json.loads,path.read_bytes().splitlines()))


def test_training_only_description_join_and_frozen_targets(tmp_path):
    d=HERE/"dataset"
    compact,alternate,combined=(tmp_path/name for name in ("descriptions.jsonl","train.jsonl","all.jsonl"))
    summary=paraphrase.build(d/"verified.jsonl",d/"expansion.jsonl",d/"challenge.jsonl",
                             compact,alternate,combined)
    original=load(d/"verified.jsonl")+load(d/"expansion.jsonl")
    train={r["id"]:r for r in original if r["split"]=="train"}
    descriptions=load(alternate)
    assert len(descriptions)==len(train)==summary["new_descriptions"]==353
    assert summary["new_programs"]==0 and set(train)=={r["description_of"] for r in descriptions}
    for r in descriptions:
        parent=train[r["description_of"]]
        assert r["prompt"]!=parent["prompt"] and r["id"]!=parent["id"]
        assert all(r[k]==value for k,value in parent.items() if k not in {"id","prompt"})
    assert combined.read_bytes()==(d/"verified.jsonl").read_bytes()+(d/"expansion.jsonl").read_bytes()+alternate.read_bytes()
    before=[r for r in original if r["split"]!="train"]
    assert before==[r for r in load(combined) if r["split"]!="train"]


def test_render_does_not_copy_reserved_descriptions():
    d=HERE/"dataset"
    candidates=load(d/"paraphrases.jsonl")
    existing=load(d/"verified.jsonl")+load(d/"expansion.jsonl")+load(d/"challenge.jsonl")
    reserved={paraphrase.normalize(r["prompt"]) for r in existing}
    new={paraphrase.normalize(r["prompt"]) for r in candidates}
    assert not reserved & new and len(new)==len(candidates)==353
    assert {r["family"] for r in candidates}==set(paraphrase.RENDER)
