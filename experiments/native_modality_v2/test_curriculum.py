"""Numerical IDs enter and leave indexed input/output rows at the curriculum boundary."""
import importlib.util
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from curriculum import V1, mixed_example, mixed_loss, scaffold, stage_at, wire


def test_source_and_register_spans():
    source="start: mov eax,[rbp+4]\nadd ecx,eax\njnz start\n"
    assert scaffold(source,"source")==[source]
    assert scaffold(source,"operations")==["start: ",wire.OPS["mov"]," eax,[rbp+4]\n",
        wire.OPS["add"]," ecx,eax\n",wire.OPS["jne"]," start\n"]
    assert scaffold(source,"registers")==["start: ",wire.OPS["mov"]," ",wire.REG32,",[rbp+4]\n",
        wire.OPS["add"]," ",wire.REG32+1,",",wire.REG32,"\n",wire.OPS["jne"]," start\n"]
    assert [stage_at(s) for s in (1,10,11,30,31,60,61,300)]==[
        "source","source","operations","operations","registers","registers","native","native"]


def test_mixed_targets_update_both_heads(tmp_path):
    import torch
    from modeling import Engine, Settings
    spec=importlib.util.spec_from_file_location("tiny_model_helper",V1/"tests/test_modeling.py")
    helper=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper.tiny_checkpoint(tmp_path,"qwen")
    engine=Engine(tmp_path,Settings("native"),device="cpu")
    row=dict(id="fixture",prompt="return",assembly="mov eax,4\nret\n")
    example=mixed_example(engine,row,"registers")
    ids,labels=example
    response=[i for i in labels if i>=0]
    assert 0<sum(i>=engine.vocab for i in response)<len(response)
    assert ids[-len(response)+1:]==response[:-1]
    loss,count=mixed_loss(engine,[example])
    loss.backward()
    assert count==len(response) and torch.isfinite(loss)
    assert engine.native.bias.grad.abs().sum().item()>0
    assert any(p.grad is not None and p.grad.abs().sum().item()>0
               for k,p in engine.trainable().items() if not k.startswith("native."))
