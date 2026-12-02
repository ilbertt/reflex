import json
from pathlib import Path
import struct
import sys
from unittest.mock import patch

import pytest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from workbench import paths
from workbench.bench import verify,word
from workbench.designs import designs
from workbench.build import build
from workbench.runtime import Workbench,initial_memory,FONT_OFFSET
from kernel import Op
from native_path import link,wire
from convert import convert
from workbench.demo import run
from workbench.replay import replay

class FixtureConstructor:
    """Explicit test double. This is only constructed in test code."""
    def __init__(self,mapping):
        import torch
        from types import SimpleNamespace
        self.mapping=mapping
        self.vocab=160000
        self.tokenizer=SimpleNamespace(decode=lambda *a: None,batch_decode=lambda *a:None)
        self.lm=SimpleNamespace(model=torch.nn.Identity())
        self.prompt_ids=lambda _: [42]
    def generate(self,prompts,cap,constrained=True):
        response=self.mapping[prompts[0]]
        for _ in response:self.lm.model(None)
        return [dict(ids=response,passes=len(response),batch_passes=len(response),stop_reason="commit")]


@pytest.fixture(scope="module")
def records():
    return build()


def test_verified_corpus(records):
    assert len(records)==53
    assert len({r["code_sha256"] for r in records})==len(records)
    grouped={}
    for r in records:grouped.setdefault(r["template"],set()).add(r["split"])
    assert all(len(splits)==1 for splits in grouped.values())
    for category in ("calculator","drawing","files"):
        sample=next(r for r in records if r["oracle"]["category"]==category)
        other=next(r for r in records if r["oracle"]["category"]==category and r["template"]!=sample["template"])
        assert not verify(sample,bytes.fromhex(other["code_hex"]))["functional_pass"]


def test_empty_isolation_invalid_event_atomicity_and_font(tmp_path,records):
    d=Workbench(tmp_path/"desk")
    assert d.tickets()==[]
    row=next(r for r in records if r["id"]=="wb.drawing.paint.0")
    # An intentional invalid address is unnecessary: use a short allocated arena
    # and a valid reference that requires storage beyond its allocation.
    bad=next(r for r in records if r["id"]=="wb.files.rename.1")
    eng=FixtureConstructor({r["prompt"]:r["native"] for r in (row,bad)})
    first=d.create(eng,row["prompt"],tmp_path/"first",a=0x1180ff,b=0)
    d.event(16,159,119,65)
    assert d.pixel(159,119)==0x1180ff and d.inspect()["char"]==65
    before=d.read(1,8,8)
    with pytest.raises(ValueError):d.event(16,160,119)
    assert d.read(1,8,8)==before
    assert list(d.read(1,FONT_OFFSET+8*65,7))==[14,17,17,31,17,17,17]
    second=d.create(eng,bad["prompt"],tmp_path/"second",capacity=16)
    assert second!=first and d.pixel(159,119)==0
    prior=d.inspect()
    with pytest.raises(ValueError):d.event(16,7,9,65)
    assert d.inspect()==prior
    d.open(first)
    assert d.pixel(159,119)==0x1180ff
    with pytest.raises(ValueError):d.request(Op.WRITE,struct.pack("<HII",1,16,0),d.inspect()["version"])


def test_full_reference_fixture_replay(tmp_path,records):
    from types import SimpleNamespace
    rows_file=tmp_path/"rows.jsonl"
    rows_file.write_text("".join(json.dumps(r)+"\n" for r in records))
    eng=FixtureConstructor({r["prompt"]:r["native"] for r in records})
    args=SimpleNamespace(corpus=rows_file,ids=["wb.calculator.product.0","wb.drawing.paint.0","wb.files.rename.1"],
                         out=tmp_path/"records",adapter="fixture",backbone="fixture",binder=None,max_tokens=384)
    with patch("workbench.demo.load_engine",return_value=eng):run(args)
    score=replay(args.out,rows_file)
    assert score["verified_programs"]==3 and score["verified_resumed_traces"]==3
    assert score["verified_applied_blocks"]==1 and score["verified_screenshots"]==6
    assert score["verified_animation_frames"]==48
    assert score["executable_attempts"]==1 and score["verified_executable_successes"]==1


def test_glyph_lookup_is_available_to_numerical_guest(tmp_path):
    # Read a row of glyph A from the supplied atlas and paint all five dots.
    asm="\n".join(["mov rbp,0x10100000",f"mov eax,[rbp+{FONT_OFFSET+65*8}]","and eax,31","xor ecx,ecx",
                   "loop:","xor edx,edx","test eax,16","jz save","not edx","save:","mov [r15+rcx*4],edx",
                   "shl eax,1","inc ecx","cmp ecx,5","jb loop","xor eax,eax","jmp exit"])
    ids=wire.symbols(convert(asm))
    desk=Workbench(tmp_path/"db")
    desk.create(FixtureConstructor({"glyph":ids}),"glyph",tmp_path/"image")
    desk.event()
    assert [desk.pixel(i,0) for i in range(5)]==[0,0xffffffff,0xffffffff,0xffffffff,0]


def test_typed_edit_journal_and_stale_rejection(tmp_path,records):
    from types import SimpleNamespace
    from binding.runtime import Action,COMMIT,FIELD,INTEGER,Packet
    from edit_control import Edit,READ,PREFIX
    from workbench.demo import play,example_inputs
    from workbench.runtime import json_file
    rows_file=tmp_path/"rows.jsonl"
    rows_file.write_text("".join(json.dumps(r)+"\n" for r in records))
    row=next(r for r in records if r["id"]=="wb.drawing.paint.0")
    model=FixtureConstructor({row["prompt"]:row["native"],PREFIX+"Read A.":Edit(READ,0).words()})
    class NumericPacketFixture:
        def generate(self,scope):
            return Packet(scope.nonce,(int(Action.SET),FIELD,INTEGER,COMMIT))
    desk=Workbench(tmp_path/"desk")
    folder=tmp_path/"journal"/row["id"]
    a,b=example_inputs(row)
    app=desk.create(model,row["prompt"],folder,a=a,b=b)
    result=play(desk,row,app,folder,NumericPacketFixture(),model)
    assert result["inspection"]["after"]==a
    assert result["modification_success"] and not result["stale_retry"]["applied"]
    assert result["canvas_preserved"] and result["resumed_model_free"]
    result["behavior"]=verify(row,bytes.fromhex(row["code_hex"]),hidden=True,seed=240617)
    json_file(folder/"verification.json",result)
    json_file(folder.parent/"summary.json",dict(attempts=[dict(id=row["id"],creation=True,model_free=True)]))
    assert replay(folder.parent,rows_file)["verified_edits"]==1


def test_volume_capabilities_cross_application_visibility_and_atomic_faults(tmp_path,records):
    from workbench import volumes
    desk=Workbench(tmp_path/"desk")
    row=next(r for r in records if r["id"]=="wb.files.rename.0")
    eng=FixtureConstructor({row["prompt"]:row["native"]})
    first=desk.create(eng,row["prompt"],tmp_path/"manager",a=1201,b=431)
    volume=desk.allocate_volume(16)
    ticket=desk.volume_ticket(volume)
    with pytest.raises(ValueError):volumes.read(desk.store,ticket[:8]+bytes(16))
    with pytest.raises(ValueError):volumes.mount(desk.store,b"bad",1,ticket,128)
    with pytest.raises(ValueError):desk.mount_volume(volume,8)
    desk.mount_volume(volume,128)
    desk.event(16,0,0)
    version,data=desk.volume_snapshot(volume)
    assert version==2 and struct.unpack("<IIII",data)==(1201,431,0,0)

    # A second capability-authorized program can browse and rename the same
    # volume. Its untouched private control memory is independent.
    second=desk.create(eng,row["prompt"],tmp_path/"viewer",a=6702,b=99)
    desk.mount_volume(volume,128)
    desk.event(0,0,0)
    assert word(desk.read(1,32,4),0)==431
    desk.event(1,0,0)
    assert struct.unpack_from("<II",desk.volume_snapshot(volume)[1])==(6702,431)
    desk.open(first)
    desk.event(0,0,0)
    assert desk.pixel(0,0)==6702 and word(desk.read(1,32,4),0)==431

    # A valid program attempts a read beyond its smaller granted private
    # allocation after writing to the mapped region. The worker fault discards
    # the partial frame and the external volume write together.
    asm="mov rbp,0x10100000\nmov eax,5\nmov [rbp+128],eax\nmov eax,[rbp+4096]\nxor eax,eax\njmp exit"
    ids=wire.symbols(convert(asm))
    desk.create(FixtureConstructor({"short":ids}),"short",tmp_path/"short",capacity=144)
    desk.mount_volume(volume,128)
    before=desk.volume_snapshot(volume)
    revision=desk.inspect()["version"]
    with pytest.raises(ValueError):desk.event(16,0,0)
    assert desk.inspect()["version"]==revision and desk.volume_snapshot(volume)==before


@pytest.mark.parametrize("condition",["unchanged","exception","wrong_formula","state_mismatch"])
def test_failed_patches_are_attempts(tmp_path,records,condition):
    from types import SimpleNamespace
    src = next(r for r in records if r["id"]=="wb.calculator.product.0")
    target = next(r for r in records if r["id"]=="wb.calculator.sum.0")
    different = next(r for r in records if r["id"]=="wb.calculator.difference.0")
    candidate = {"unchanged":src,"exception":src,"wrong_formula":different,"state_mismatch":target}[condition]
    engine = FixtureConstructor({src["prompt"]:src["native"],target["prompt"]:candidate["native"]})
    corpus = tmp_path/"rows.jsonl"
    corpus.write_text("".join(json.dumps(r)+"\n" for r in records))
    a=SimpleNamespace(corpus=corpus,ids=[src["id"]],out=tmp_path/"results",backbone="fixture",
                      adapter="fixture",binder=None,max_tokens=384)
    original_patch=Workbench.patch_program
    original_read=Workbench.read
    def patch_probe(self,*args,**kwargs):
        rec = json.loads((a.out/src["id"]/"verification.json").read_text())["executable_modification"]
        assert rec["attempted"] and rec["success"] is False
        if condition=="exception":
            raise ValueError("fixture generation error")
        result=original_patch(self,*args,**kwargs)
        self.disturb_observation=condition=="state_mismatch"
        return result
    def read_probe(self,region,*args,**kwargs):
        data=original_read(self,region,*args,**kwargs)
        if region==1 and getattr(self,"disturb_observation",False):
            self.disturb_observation=False
            return bytes([data[0]^1])+data[1:]
        return data
    with patch("workbench.demo.load_engine",return_value=engine),patch.object(Workbench,"patch_program",patch_probe),patch.object(Workbench,"read",read_probe):
        run(a)
    report=json.loads((a.out/src["id"]/"verification.json").read_text())
    summary=json.loads((a.out/"summary.json").read_text())["attempts"][0]
    receipt=report["executable_modification"]
    assert summary["executable_attempted"] and summary["executable"] is False
    assert receipt["attempted"] and receipt["success"] is False
    assert receipt["applied"]==(condition in ("wrong_formula","state_mismatch"))
    assert receipt["rolled_back"]==receipt["applied"]
    assert "rollback_error" not in receipt
    checks=replay(a.out,corpus)
    assert checks["executable_attempts"]==1 and checks["verified_executable_successes"]==0
    if condition=="state_mismatch":
        assert receipt["behavior"]["functional_pass"] and not receipt["state_preserved"]


def test_declined_typed_edit_counts_as_failure_even_when_initial_value_matches(tmp_path,records):
    from binding.runtime import COMMIT,DECLINE,Packet
    from edit_control import Edit,READ,PREFIX
    from workbench.demo import play
    row=next(r for r in records if r["id"]=="wb.calculator.product.0")
    engine=FixtureConstructor({row["prompt"]:row["native"],PREFIX+"Read A.":Edit(READ,0).words()})
    class Declines:
        def generate(self,scope):
            return Packet(scope.nonce,(DECLINE,COMMIT))
    desk=Workbench(tmp_path/"desk")
    folder=tmp_path/"app"
    app=desk.create(engine,row["prompt"],folder,a=137,b=7)
    with patch("workbench.demo.example_inputs",return_value=(137,7)):
        obs=play(desk,row,app,folder,Declines(),engine)
    receipt=obs["model_edits"][0]["receipt"]
    assert receipt["ok"] and not receipt["applied"] and obs["modification_success"] is False
