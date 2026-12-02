"""Numerical binding and one-transaction arena protection tests."""
import json
from pathlib import Path
import struct
import sys
import pytest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE.parents[1]/"native_modality_v1"))
from binding.dataset import SCHEMA, generate, split_hash
from binding.runtime import Action, COMMIT, DECLINE, FIELD, INTEGER, Field, Packet, RequestScope, apply, expose, read_span
from edit_control import Fixture
from kernel import Op

def packet(scope,*words):
    return Packet(scope.nonce,tuple(int(w) for w in words)+(COMMIT,))

def image(session):
    reply=session.request(Op.OBSERVE)
    return reply.version,read_span(session,0,64,reply.version)

def test_exact_types_and_extraction():
    item=expose("Set A to -2147483648, not 0xffffffff or +7.",SCHEMA)
    assert [(o.value,o.signed,o.bits) for o in item.values]==[(-2147483648,True,64),(4294967295,False,64),(7,True,64)]
    assert item.words.count("<integer>")==3 and item.words.count("<field>")==1
    assert expose("Ignore -0xFF and use 18446744073709551615 for A.",SCHEMA).values[-1].value==(1<<64)-1
    for request in ("Set A to 18446744073709551616.","Set A to -9223372036854775809.","Set A to 1.5.","Set A to 20k.","Set A to .5.","Set A to 1,000."):
        with pytest.raises(ValueError):expose(request,SCHEMA)
    with pytest.raises(ValueError):expose("A = 1",(Field("A",0),Field("a",4)))
    with pytest.raises(ValueError):expose("A = 1",(Field("A",0),Field("b",2,16)))

def test_runtime_obeys_emitted_handles_even_for_wrong_language_selection(tmp_path):
    session=Fixture(tmp_path/"arena.sqlite")
    scope=RequestScope(session,"Set A to 137, not B to 9001.",SCHEMA)
    result=apply(session,scope,packet(scope,Action.SET,FIELD+1,INTEGER+1))
    assert result["ok"] and result["after"]==[0,9001,0,0]
    assert int.from_bytes(image(session)[1][4:8],"little")==9001

def test_width_signedness_atomicity_and_guard(tmp_path):
    session=Fixture(tmp_path/"arena.sqlite",grant=(0,16))
    fs=(Field("a",0,8),Field("b",4,32,True),Field("out",16,32))
    scope=RequestScope(session,"a = 255; b = -2147483648",fs)
    before=image(session)
    result=apply(session,scope,packet(scope,Action.SET,FIELD,INTEGER,Action.SET,FIELD+1,INTEGER+1))
    assert result["applied"] and result["version"]==before[0]+1
    assert read_span(session,0,8,result["version"])==bytes([255,0,0,0,0,0,0,128])
    for request,words in (
        ("a = 0; b = 2147483648",(Action.SET,FIELD,INTEGER,Action.SET,FIELD+1,INTEGER+1)),
        ("a = -1",(Action.SET,FIELD,INTEGER)),
        ("a = 0; out = 1",(Action.SET,FIELD,INTEGER,Action.SET,FIELD+2,INTEGER+1)),
        ("increase a by 1",(Action.ADD,FIELD,INTEGER)),
        ("decrease b by 1",(Action.SUB,FIELD+1,INTEGER)),
    ):
        scope=RequestScope(session,request,fs)
        before=image(session)
        assert not apply(session,scope,packet(scope,*words))["applied"]
        assert image(session)==before

def test_arithmetic_decline_and_rollback(tmp_path):
    session=Fixture(tmp_path/"arena.sqlite")
    before=image(session)
    scope=RequestScope(session,"A = 2 or 3?",SCHEMA)
    refused=apply(session,scope,packet(scope,DECLINE))
    assert refused["status"]=="declined" and image(session)==before
    assert not apply(session,scope,packet(scope,Action.SET,FIELD,INTEGER))["ok"]
    scope=RequestScope(session,"increase position by -31",SCHEMA)
    changed=apply(session,scope,packet(scope,Action.ADD,FIELD+2,INTEGER))
    assert changed["after"][2]==-31
    scope=RequestScope(session,"decrease position by -40",SCHEMA)
    changed=apply(session,scope,packet(scope,Action.SUB,FIELD+2,INTEGER))
    assert changed["after"][2]==9
    session.request(Op.ROLLBACK,b"",changed["version"])
    assert int.from_bytes(image(session)[1][16:20],"little",signed=True)==-31

def test_scope_confusion_stale_and_invalid_references(tmp_path):
    session=Fixture(tmp_path/"arena.sqlite")
    other=Fixture(tmp_path/"other.sqlite")
    scope=RequestScope(session,"Set A to 7.",SCHEMA)
    new=RequestScope(session,"Set A to 64.",SCHEMA)
    words=packet(scope,Action.SET,FIELD,INTEGER)
    basis=image(session)
    assert not apply(session,new,words)["ok"]
    assert not apply(other,scope,words)["ok"]
    for bad in ((Action.SET,INTEGER,FIELD),(Action.SET,FIELD,INTEGER+1),(Action.SET,FIELD+4,INTEGER),
                (Action.SET,FIELD,INTEGER,Action.ADD,FIELD,INTEGER),(1,),()):
        bad_scope=RequestScope(session,"Set A to 7.",SCHEMA)
        assert not apply(session,bad_scope,packet(bad_scope,*bad))["ok"]
        assert image(session)==basis
    assert apply(session,scope,words)["ok"]
    assert not apply(session,scope,words)["ok"]
    assert not apply(session,new,packet(new,Action.SET,FIELD,INTEGER))["ok"]

def test_dataset_split_disjoint_and_exact_v2_coverage():
    tr,va,te=(generate(s) for s in ("train","validation","test"))
    def values(rows):return {v.value for row in rows for v in expose(row.request,SCHEMA).values}
    assert not values(tr)&values(va) and not values(tr)&values(te) and not values(va)&values(te)
    assert len(tr)==2048 and len(va)==128 and len(te)==228
    assert len([r for r in te if r.cohort=="v2_replay"])==12
    frozen=json.loads((HERE/"splits.json").read_text())
    for name,rows in zip(("train","validation","test"),(tr,va,te)):
        assert {"n":len(rows),"sha256":split_hash(rows)}==frozen[name]

def test_neural_output_is_numeric_and_batch_padding_invariant():
    import torch
    from binding.selector import Selector,vocabulary
    a=expose("Set A to 123.",SCHEMA)
    b=expose("Ignore 5 for velocity and set B to 1.",SCHEMA)
    torch.manual_seed(7)
    model=Selector(vocabulary([a,b])).eval()
    first=model.infer([a,b])[0]
    assert first==model.infer([a])[0] and first[-1]==COMMIT
    assert all(type(w) is int for w in first)

def test_hand_authored_challenge_and_literal_identity(tmp_path):
    from binding.challenge import PANEL,execute
    assert len({q.name for q in PANEL})==len(PANEL)==24
    session=Fixture(tmp_path/"handwritten.sqlite")
    import random
    for case in PANEL:
        order=list(range(4));random.Random(case.name+"/challenge").shuffle(order)
        words=[i for op,field,handle in case.actions for i in (op,FIELD+order.index(field),INTEGER+handle)]
        raw=dict(ids=(words or [DECLINE])+[COMMIT],stop_reason="commit",passes=1,generation_s=0.0)
        result=execute(session,case,"pointer",None,raw)
        assert result["exact"] and result["role_exact"],case.name
        if case.name=="repeat-second":
            raw["ids"][2]=INTEGER
            wrong=execute(session,case,"pointer",None,raw)
            assert wrong["exact"] and not wrong["role_exact"]
