import json
from pathlib import Path
import struct
import sys

import pytest

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import edit_control as ec
from kernel import Op
import wire


class FixtureEngine:
    def __init__(self,words,stop="commit",during=None):
        self.words,self.stop,self.during=words,stop,during
        self.calls=[]

    def generate(self,prompts,limit,*,constrained):
        assert constrained is False
        self.calls.append((prompts,limit))
        if self.during:
            self.during()
        return [dict(ids=self.words,stop_reason=self.stop)]


def test_target_roundtrip():
    for offset in (0,4,20,65532):
        for value in (None,-2147483648,-1,0,42,255,4294967295):
            cmd=ec.Edit(ec.READ if value is None else ec.WRITE,offset,value)
            assert ec.decode(cmd.words())==cmd


@pytest.mark.parametrize("words",[
    [],[True],ec.Edit(ec.WRITE,2,7).words(),ec.Edit(ec.WRITE,0,1<<32).words(),
    ec.Edit(ec.READ,65536).words(),ec.Edit(ec.READ,0).words()[:-1],
    [ec.READ,ec.REGION,wire.MEM32,wire.IMM,wire.MORE,wire.LAST,wire.COMMIT],
    [ec.WRITE,ec.REGION,wire.MEM32,wire.IMM,wire.LAST,wire.COMMIT],
    ec.Edit(ec.READ,0).words()[:-1]+[wire.COMMIT,wire.COMMIT],
    [ec.READ,wire.REGION+2,wire.MEM32,wire.IMM,wire.LAST,wire.COMMIT],
])
def test_invalid_streams(words):
    with pytest.raises(ValueError):
        ec.decode(words)


def test_learning_rows_verified_and_held_out(tmp_path):
    path=tmp_path/"edits.jsonl"
    info=ec.build_dataset(path)
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    assert info["rows"]==len(rows)==len({r["prompt"] for r in rows})
    assert all(r["verified"] and r["native"][-1]==wire.COMMIT for r in rows)
    pairs={}
    for r in rows:
        target=r["target"]
        if target["operation"]=="write":
            key=target["offset"],target["value"]
            assert pairs.setdefault(key,r["split"])==r["split"]
    train={k for k,s in pairs.items() if s=="train"}
    for off,value in pairs:
        assert off in {x for x,_ in train} and value in {v for _,v in train}


def test_real_dispatch_uses_model_output_and_version(tmp_path):
    session=ec.Fixture(tmp_path/"live.sqlite",grant=(4,4))
    write=FixtureEngine(ec.Edit(ec.WRITE,4,-3).words())
    v=session.request(Op.OBSERVE).version
    result=ec.generate_and_apply(write,session,"Please change B.",expected_version=v)
    assert result["ok"] and result["applied"] and result["before"]==0 and result["after"]==2**32-3
    assert write.calls==[([ec.PREFIX+"Please change B."],24)]
    denied=FixtureEngine(ec.Edit(ec.WRITE,0,15).words())
    refusal=ec.generate_and_apply(denied,session,"Some text")
    assert refusal["status"]=="refused" and "DENIED" in refusal["error"]
    assert session.request(Op.OBSERVE).version==v+1
    read=FixtureEngine(ec.Edit(ec.READ,4).words())
    obs=ec.generate_and_apply(read,session,"Inspect B.")
    assert obs["ok"] and not obs["applied"] and obs["before"]==obs["after"]==2**32-3
    assert session.request(Op.OBSERVE).version==v+1
    stale=ec.generate_and_apply(read,session,"B now?",expected_version=v)
    assert stale["status"]=="refused" and len(read.calls)==1


def test_boundary_during_inference_and_incomplete_output(tmp_path):
    session=ec.Fixture(tmp_path/"race.sqlite",grant=(0,4))
    current=session.request(Op.OBSERVE).version
    mutate=lambda:session.request(Op.WRITE,struct.pack("<HII",1,0,11),current)
    engine=FixtureEngine(ec.Edit(ec.WRITE,0,7).words(),during=mutate)
    result=ec.generate_and_apply(engine,session,"Store 7 in A.")
    assert result["status"]=="refused" and "STALE" in result["error"]
    assert ec.read_word(session,0,current+1)==11
    truncated=FixtureEngine(ec.Edit(ec.WRITE,0,22).words(),stop="length")
    assert not ec.generate_and_apply(truncated,session,"Set A to 22.")["applied"]
    assert session.request(Op.OBSERVE).version==current+1


def test_wrong_decodable_command_is_a_functional_failure(tmp_path):
    session=ec.Fixture(tmp_path/"wrong.sqlite")
    row=next(r for r in ec.dataset_rows() if r["target"]["operation"]=="write" and r["target"]["offset"]==0)
    result=ec.trial(session,row,ec.Edit(ec.WRITE,4,row["target"]["value"]).words(),"commit")
    assert result["applied"] and result["ok"] and not result["functional_pass"]
