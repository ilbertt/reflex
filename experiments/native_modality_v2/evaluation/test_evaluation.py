import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run


def module(name):
    spec = importlib.util.spec_from_file_location("reflex_v2_test_"+name,HERE/(name+".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.fixture(scope="module")
def rows():
    return run.read_rows(run.V2/"data/verified.jsonl")


def test_score_dual_linker_golden_and_truncation(rows):
    row = next(r for r in rows if r["split"]=="validation")
    native = run.score(row,dict(ids=row["native"],stop_reason="commit"),"native")
    text = run.score(row,dict(ids=[],source=row["assembly"],stop_reason="eos"),"assembly")
    assert native["functional_pass"] and native["code_sha256"]==row["code_sha256"]
    assert text["functional_pass"]
    truncated = run.score(row,dict(ids=[],source=row["assembly"],stop_reason="length"),"assembly")
    assert truncated["behavior_pass"] and not truncated["functional_pass"]
    malformed = run.score(row,dict(ids=[64],stop_reason="length"),"native")
    assert not malformed["valid_abi"] and not malformed["encoded"]
    disguised = run.score(row,dict(ids=row["native"],source="unused",stop_reason="commit"),"native")
    assert not disguised["encoded"]


def test_feedback_audits_and_denies_heldout(rows):
    feedback = module("feedback")
    ref = next(r for r in rows if r["id"].startswith("v2.") and r["split"]=="train")
    event = {k:ref[k] for k in ("id","prompt","family","split")}
    event.update(ids=ref["native"],arm="native",stop_reason="commit",functional_pass=True,trial=1)
    wrong = dict(event,ids=[64,513,6,80,80,37,65])
    pool, audit = feedback.build(rows,[event,event,wrong],3,2,False)
    assert len(pool)==1 and pool[0]["replay_kind"]=="sampled_reference"
    assert [a["status"] for a in audit]==["sampled_reference","verified_but_duplicate_or_capped",
                                          "failed_public_replay"]
    assert audit[0]["audit"]["frames"] > audit[0]["public"]["frames"]
    with pytest.raises(ValueError,match="outside"):
        feedback.build(rows,[event,dict(event,split="test")],3,2,False)


def test_complete_terminal_transaction_with_fixture_generators(rows, tmp_path, monkeypatch):
    """Kernel integration with controlled emissions; this fixture is never a live demo."""
    import modeling
    from edit_control import Edit, READ, WRITE
    demo = module("demo")
    row = next(r for r in rows if r["id"]=="v2.signal_meter.rise.A.1")
    generated = []
    class Fixture:
        vocab = 9999
        tokenizer = SimpleNamespace(decode=lambda *a:None,batch_decode=lambda *a:None)
        def prompt_ids(self,_text):
            return [42]
        def generate(self,prompts,max_tokens,*,constrained):
            prompt = prompts[0]
            if constrained:
                words = row["native"]
            elif prompt.endswith("Read A."):
                words = Edit(READ,0).words()
            else:
                profile = self.prompt_ids(prompt)
                assert profile[-1]==42 and all(i>=self.vocab for i in profile[:-1])
                assert len(profile)>3
                words = Edit(WRITE,0,7).words()
            generated.append(words)
            return [dict(ids=words,stop_reason="commit",passes=len(words),generation_s=0.)]
    monkeypatch.setattr(modeling,"load_for_inference",lambda *_:Fixture())
    args = SimpleNamespace(backbone="fixture",adapter="fixture",edit_adapter="fixture",
                           a=1,b=3,writable_offset=0,writable_bytes=4,max_tokens=256)
    report = {}
    demo.sample(args,row,tmp_path,report)
    assert len(generated)==3
    assert report["functional_pass"] and report["inspection"]["after"]==1
    assert report["counterfactual_visual_change"]==[True, True, True]
    assert report["modification"]["after"]==7 and not report["stale_retry"]["applied"]
    assert not json.loads((tmp_path/"resume/resume.json").read_text())["model_loaded"]


def test_batched_sampling_panel_and_numerical_guard(rows, tmp_path):
    from torch import nn
    ref = next(r for r in rows if r["split"]=="validation")
    class Fixture:
        tokenizer = SimpleNamespace(decode=lambda *a:"text",batch_decode=lambda *a:"text")
        lm = SimpleNamespace(model=nn.Identity())
        def generate(self,prompts,max_tokens,**kwargs):
            with pytest.raises(AssertionError):
                self.tokenizer.decode([])
            words = ref["native"] if kwargs["temperature"] else [64,513,6,80,80,37,65]
            for word in words:
                self.lm.model(word)
            return [dict(ids=words,stop_reason="commit",passes=len(words),batch_passes=len(words),
                         generation_s=.01) for _ in prompts]
    args = SimpleNamespace(out=tmp_path/"out.jsonl",arm="native",splits=["validation"],samples=2,
                           batch_size=4,seed=12,temperature=.7,top_k=20,max_tokens=256)
    records = run.evaluate(Fixture(),[ref],args)
    result = run.summary(records)["validation"]
    assert not result["greedy_passed"] and result["sampled_any_passed"]==1
    assert result["k"]==2 and len(records)==3 and result["actual_batch_neural_calls"]==7
    # Simulate a historical change to validation-tape scoring and verify that
    # all neural outputs and measured prompt-to-install times survive regrading.
    old = dict(records[1], trial=0, functional_pass=False)
    old.pop("measured_batch_forward_calls")  # Early cohorts logged decoder steps.
    original = tmp_path/"prefreeze.jsonl"
    original.write_text(json.dumps(old)+"\n")
    original.with_suffix(".summary.json").write_text(json.dumps(dict(corpus_sha256="earlier")))
    digest = run.sha(original.read_bytes())
    dest = tmp_path/"frozen.jsonl"
    grader = module("regrade")
    updated = grader.regrade(original,dest,run.V2/"data/verified.jsonl")
    current = json.loads(dest.read_text())
    assert updated["cohorts"]["validation"]["greedy_passed"]==1
    assert updated["cohorts"]["validation"]["forward_calls_source"]=="decoder_steps"
    assert updated["regraded_from"]["changed_attempts"]==[dict(id=old["id"],trial=0,before=False,after=True)]
    assert current["prior_execution"]["functional_pass"] is False
    assert all(current[k]==old[k] for k in ("ids","generation_s","batch_wall_s","construction_ns","prompt_to_image_s"))
    assert run.sha(original.read_bytes())==digest and updated["verifier_sha256"]==run.verifier_hashes()
    with pytest.raises(ValueError,match="fresh output"):
        grader.regrade(original,dest,run.V2/"data/verified.jsonl")
    assert run.select(rows,["validation"],ids=[ref["id"]])==[ref]
    with pytest.raises(ValueError,match="requested splits"):
        run.select(rows,["test"],ids=[ref["id"]])


def test_real_qwen_direct_integer_output(tmp_path):
    """Tiny random transformer exercises cached native decoding with text interfaces disabled."""
    import torch
    from modeling import Engine, Settings
    src = run.V1/"tests/test_modeling.py"
    spec = importlib.util.spec_from_file_location("reflex_v1_tiny_test_helper",src)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper.tiny_checkpoint(tmp_path,"qwen")
    engine = Engine(tmp_path,Settings("native"),device="cpu").prepare_inference()
    with run.numeric_guard(engine),run.forward_counter(engine) as calls:
        generation, = engine.generate(["Show a signal."],4,constrained=True)
    assert calls[0]==generation["batch_passes"]==4
    assert generation["ids"][:2]==[64,513] and all(type(w) is int for w in generation["ids"])
    assert "source" not in generation and "raw" not in generation
