import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import sys
import pytest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from workbench import paths
from workbench.build import build
from workbench.patch_pairs import build as pair_data,protected
from workbench.patch_study import paired,live,replay,load_pairs,UPDATES
from workbench.runtime import json_file,observed_block_input
from workbench.test_workbench import FixtureConstructor
from modeling import BEGIN


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    f=tmp_path_factory.mktemp("fixture")/"rows.jsonl"
    f.write_text("".join(json.dumps(r)+"\n" for r in build()))
    return f,load_pairs(f)


def test_frozen_patch_split_and_prefix(bank):
    _,(rows,train,tests,manifest)=bank
    assert len(train)==72 and len(tests)==8
    for p in train:
        a,b=rows[p["source"]],rows[p["target"]]
        assert a["split"]==b["split"]=="train" and not protected(a,b)
    for p in tests:
        assert protected(rows[p["source"]],rows[p["target"]])
    eng=FixtureConstructor({})
    with observed_block_input(eng,[13,71]):
        assert eng.prompt_ids("x")==[eng.vocab+BEGIN,eng.vocab+13,eng.vocab+71,42]
    assert eng.prompt_ids("x")==[42]


def test_all_paired_and_live_kernel_replays(tmp_path,bank):
    source,(rows,_,tests,manifest)=bank
    class RelativeFixture(FixtureConstructor):
        def __init__(self,right):
            super().__init__({})
            self.right=right
        def generate(self,prompts,cap,constrained=True):
            words=[w-self.vocab for w in self.prompt_ids(prompts[0])[1:-1]]
            p=next(p for p in tests if p["prompt"]==prompts[0] and p["observed"]==words)
            self.mapping[prompts[0]]=rows[p["target"] if self.right else p["source"]]["native"]
            return super().generate(prompts,cap,constrained)
    base,patcher=RelativeFixture(False),RelativeFixture(True)
    out=tmp_path/"results"
    out.mkdir()
    baseline=paired(out/"baseline",base,rows,tests)
    adapted=paired(out/"adapted",patcher,rows,tests)
    assert baseline["passed"]==0 and adapted["passed"]==8
    src=rows[tests[0]["source"]]
    creator=FixtureConstructor({src["prompt"]:src["native"]})
    placeholder=tmp_path/"label"
    placeholder.write_text("fixture")
    a=SimpleNamespace(out=out,adapter=placeholder,export=placeholder,creator=placeholder,corpus=source)
    real=live(a,creator,patcher,rows,tests[0])
    assert real["creation"] and real["patched"] and real["resumed_model_free"]
    result=json.loads((out/"live/verification.json").read_text())
    assert result["product_value"]==35 and result["sum_value"]==12
    json_file(out/"summary.json",dict(baseline=baseline,adapted=adapted,live=real,protocol_sha256=manifest["pair_sha256"]))
    replay(a)


def test_real_tiny_training_and_bundled_export(tmp_path,bank,monkeypatch):
    import importlib.util
    import random
    import torch
    from workbench import patch_study as study
    from modeling import Engine,Settings,read_inference_adapter
    from export_adapter import export
    corpus,(rows,pairs,_,_)=bank
    spec=importlib.util.spec_from_file_location("tiny_model_patch_fixture",paths.V1/"tests/test_modeling.py")
    utils=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    base=tmp_path/"base"
    base.mkdir()
    utils.tiny_checkpoint(base,"qwen")
    monkeypatch.setattr("modeling._device",lambda:torch.device("cpu"))
    model=Engine(base,Settings("native")).train()
    opt=torch.optim.AdamW(model.trainable().values())
    utils.save(model,opt,random.Random(42),0,[],tmp_path/"original",{})
    original=tmp_path/"original.safetensors"
    export(tmp_path/"original",original,backbone=base)
    out=tmp_path/"run"
    out.mkdir()
    args=SimpleNamespace(backbone=base,adapter=original,corpus=corpus,out=out,
                         checkpoint_dir=tmp_path/"resumable",export=tmp_path/"selected.safetensors")
    monkeypatch.setattr(study,"UPDATES",1)
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:metadata=study.train_adapter(args,rows,pairs)
    finally:torch.set_num_threads(previous)
    assert metadata["updates"]==1 and metadata["target_tokens"]>0
    before=read_inference_adapter(original)
    after=read_inference_adapter(args.export)
    assert before["spec"]==after["spec"]
    assert all(torch.equal(t,after["anchors"][k]) for k,t in before["anchors"].items())
    assert any(not torch.equal(t,after["parameters"][k]) for k,t in before["parameters"].items())
