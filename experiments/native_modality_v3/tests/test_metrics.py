import importlib.util
import json
from pathlib import Path
import sys

import pytest

HERE=Path(__file__).resolve().parents[1]
# Use the v3 module even when earlier tests have imported v2's metrics.py.
spec=importlib.util.spec_from_file_location("reflex_v3_metrics",HERE/"metrics.py")
metrics=importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)


def pack(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj)+"\n")


def manifest(out):
    rows=[
        dict(id="a",split="test",cohort="familiar",template_group="rule1",code_sha256="img1"),
        dict(id="a.para",split="test",cohort="paraphrase",template_group="rule1",code_sha256="img1"),
        dict(id="b",split="test",cohort="unfamiliar",template_group="rule2",code_sha256="img2"),
        dict(id="val",split="validation",cohort="familiar",template_group="valrule",code_sha256="img3"),
    ]
    pack(out/"corpus-manifest.json",dict(corpus_sha256="frozen",rows=rows,splits={"test":3,"validation":1}))
    return rows


def add_panel(out,rows,name,passed,phase="final"):
    arm="assembly" if name.startswith("assembly") else "native"
    records=[]
    for row in rows:
        rec=dict(**{k:row[k] for k in ("id","cohort","template_group","split")},
                 ids=[9,1],passes=2,batch_size=1,batch_index=0,batch_forwards=2,
                 linked=True,arm=arm,category="pass" if row["id"] in passed else "wrong_behavior_or_fault",
                 passed=row["id"] in passed,family="sequence",execution_ns=480,linking_ns=300,
                 generation_s=.125,prompt_to_executable_s=.126,
                 disabled_text_interfaces=["decode"] if arm=="native" else [])
        records.append(rec)
    raw=out/phase/(name+".jsonl")
    raw.parent.mkdir(parents=True,exist_ok=True)
    raw.write_text("".join(json.dumps(r)+"\n" for r in records))
    summary=metrics.summarize(records)
    pack(raw.with_suffix(".summary.json"),dict(**summary,raw_sha256=metrics.sha(raw),
                                               corpus_sha256="frozen",adapter_sha256=name,cap=384))
    return raw


def test_paired_seeds_preserve_image_and_group_denominators(tmp_path):
    rows=manifest(tmp_path)
    for seed in metrics.SEEDS:
        for method in metrics.METHODS:
            passed={"a","b"} if method=="direct" and seed!=137 else {"a.para","b"}
            if method=="assembly": passed={"a"}
            add_panel(tmp_path,rows[:3],f"{method}-{seed}",passed)
    data=metrics.aggregate(tmp_path,tmp_path/"no-prior",strict=True)
    d=data["final"]["direct-42"]
    assert d["overall"]["tasks"]==3 and d["by_reference_image"]["distinct"]==2
    assert d["by_reference_image"]["any_pass"]==2 and d["by_reference_image"]["all_pass"]==1
    assert d["by_reference_image"]["macro_pass_fraction"]==.75
    p=data["paired"]["direct_vs_assembly"]["seeds"]["42"]["overall"]
    assert p["both_passed"]==1 and p["left_only"]==["b"] and p["right_only"]==[]
    assert data["paired"]["direct_vs_assembly"]["overall"]["positive"]==3
    assert data["primary_by_method"]["direct"]["overall"]["tasks_per_seed"]=={42:3,91:3,137:3}
    assert d["overall"]["median_execution_ms"]==.00048


def test_fail_closed_missing_cohorts_and_modified_or_swapped_labels(tmp_path):
    rows=manifest(tmp_path)
    raw=add_panel(tmp_path,rows[:3],"direct-42",set())
    assert not metrics.aggregate(tmp_path,tmp_path/"no-prior")["primary_complete"]
    with pytest.raises(ValueError,match="nine fixed"):
        metrics.aggregate(tmp_path,tmp_path/"no-prior",strict=True)
    data=raw.read_text()
    raw.write_text(data+"\n")
    with pytest.raises(ValueError,match="digest"):
        metrics.aggregate(tmp_path,tmp_path/"no-prior")
    raw.write_text(data)
    raw.unlink()
    with pytest.raises(ValueError,match="artifact archive"):
        metrics.aggregate(tmp_path,tmp_path/"no-prior")
    bad=add_panel(tmp_path,[rows[0],rows[0],rows[2]],"direct-42",set())
    with pytest.raises(ValueError,match="duplicate"):
        metrics.aggregate(tmp_path,tmp_path/"no-prior")
    assert bad.exists()


def test_selection_uses_validation_only_and_distinguishes_unattempted_edits(tmp_path):
    rows=manifest(tmp_path)
    add_panel(tmp_path,rows[-1:],"direct-42-1000",{"val"},"validation")
    add_panel(tmp_path,rows[-1:],"progressive-42-1000",set(),"validation")
    add_panel(tmp_path,rows[:3],"progressive-42",{"a","a.para","b"})
    pack(tmp_path/"selection.json",dict(primary_checkpoint=1000,live_method="direct",live_model="direct-42"))
    pack(tmp_path/"demos/primary/summary.json",dict(source="fresh_native_generation",initial_apps=0,attempts=[
        dict(id="calc",creation=True,personalization=False,model_free=True,executable=None),
        dict(id="stroke",creation=False,personalization=None,model_free=False,executable=None)]))
    data=metrics.aggregate(tmp_path,tmp_path/"no-prior")
    assert data["selection"]["live_method"]=="direct"
    change=data["demos"]["primary"]["totals"]["personalization"]
    assert (change["passed"],change["tasks"],change["unmeasured"])==(0,1,1)
    pack(tmp_path/"selection.json",dict(primary_checkpoint=1000,live_method="progressive"))
    with pytest.raises(ValueError,match="validation rule"):
        metrics.aggregate(tmp_path,tmp_path/"no-prior")


def test_binding_threshold_cannot_hide_destination_regression(tmp_path):
    manifest(tmp_path)
    def binding(exact, destination):
        return dict(unambiguous_direct=dict(n=20,exact=exact,destination_n=20,destination_correct=destination))
    path=tmp_path/"binding/metrics.json"
    pack(path,dict(arms=dict(pointer=binding(19,19),v1_direct=binding(2,20))))
    data=metrics.aggregate(tmp_path,tmp_path/"no-prior")
    assert data["binding_target"]["primary_exact"]["fraction"]==.95
    assert not data["binding_target"]["meets_exact_and_destination_rule"]
    pack(path,dict(arms=dict(pointer=binding(19,20),v1_direct=binding(2,20))))
    assert metrics.aggregate(tmp_path,tmp_path/"no-prior")["binding_target"]["meets_exact_and_destination_rule"]


def test_patch_denominator_uses_attempts_and_checks_state_and_rollback(tmp_path):
    base = tmp_path/"demos/primary"
    cases = {
        "good": (True, dict(applied=True, state_preserved=True, behavior={"functional_pass":True})),
        "different_state": (True, dict(applied=True, state_preserved=False,
                                       rolled_back=True, behavior={"functional_pass":True})),
        "rolled_back": (True, dict(applied=True, state_preserved=True,
                                   rolled_back=True, behavior={"functional_pass":True})),
        "refused": (None, dict(applied=False, error="unchanged candidate")),
        "exception": (False, dict(attempted=True, applied=False, error="failed")),
        "no_patch": (None,None),
    }
    pack(base/"summary.json",dict(attempts=[dict(id=k,executable=v[0]) for k,v in cases.items()]))
    for name,(_,receipt) in cases.items():
        if receipt is not None:
            pack(base/name/"verification.json",dict(executable_modification=receipt))
    result=metrics.demos(tmp_path)["primary"]
    assert result["totals"]["executable"]==dict(passed=1,tasks=5,fraction=.2,unmeasured=1)
    assert result["end_to_end_per_requested_app"]["executable"]==dict(passed=1,tasks=6,fraction=1/6)
    for row in result["attempts"]:
        old,receipt=cases[row["id"]]
        assert row["indexed_executable"] is old
        assert row.get("executable_modification")==receipt
