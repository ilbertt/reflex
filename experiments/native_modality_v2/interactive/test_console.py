import builtins
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from interactive import console
from edit_control import Edit, READ, WRITE
from kernel import Op
from modeling import BEGIN
from native_path import wire


class FixtureModel:
    """Controlled protocol emissions for integration tests only."""
    vocab = 9999
    tokenizer = SimpleNamespace(decode=lambda *args:None,batch_decode=lambda *args:None)

    def __init__(self,outputs):
        self.outputs = iter(outputs)
        self.prompts = []

    def prompt_ids(self,_text):
        return [17]

    def generate(self,prompts,max_tokens,*,constrained):
        self.prompts.append((prompts[0],self.prompt_ids(prompts[0]),constrained))
        words,stop = next(self.outputs)
        return [dict(ids=words,stop_reason=stop,generation_s=0.01,passes=len(words))]


@pytest.fixture
def streams():
    dataset = HERE.parent/"data/verified.jsonl"
    row = next(r for r in map(json.loads,dataset.read_text().splitlines()) if r["id"]=="v2.signal_meter.integrate.A.1")
    return row["native"],Edit(READ,0).words(),Edit(WRITE,0,7).words()


def interactive(monkeypatch,commands,args):
    instructions = iter(commands)
    monkeypatch.setattr(builtins,"input",lambda _prompt:next(instructions))
    console.main(args)


def test_full_session_numerical_observation_and_model_free_resume(tmp_path,monkeypatch,streams):
    program,read,write = streams
    constructor = FixtureModel([(program,"commit")])
    editor = FixtureModel([(read,"commit"),(write,"commit")])
    monkeypatch.setattr(console,"load_native",lambda _,adapter:constructor if str(adapter)=="builder" else editor)
    folder,db = tmp_path/"sessions",tmp_path/"app.sqlite"
    interactive(monkeypatch,["An original free-form application request.", "step 0", "inspect Get the first word.",
                             "modify Give A the value seven.", "step 0", "quit"],
                ["--db",str(db),"--artifact-dir",str(folder),"--adapter","builder","--backbone","fixture",
                 "--a","3","--grant-word","0"])
    dest, = folder.iterdir()
    assert constructor.prompts==[("An original free-form application request.",[17],True)]
    inspection,edit = map(json.loads,(dest/"controls.jsonl").read_text().splitlines())
    prefix = [BEGIN,*read,wire.IMM,*wire.integer(3)]
    assert inspection["ok"] and not inspection["applied"] and inspection["after"]==3
    assert edit["ok"] and edit["applied"] and (edit["before"],edit["after"])==(3,7)
    assert edit["observation_input_ids"]==prefix
    assert editor.prompts[1][1]==[editor.vocab+s for s in prefix]+[17]
    assert [json.loads(v)["pixel_0_0"] for v in (dest/"frames.jsonl").read_text().splitlines()]==[3,10]
    # Execute through the public entry point in a new interpreter. Make neural
    # imports fatal so that a fallback constructor/editor cannot pass this test.
    bootstrap = ("import sys,runpy\n"
                 "class Deny:\n"
                 " def find_spec(self,name,*args):\n"
                 "  if name in ('torch','transformers','modeling'): raise AssertionError(name)\n"
                 "sys.meta_path.insert(0,Deny())\n"
                 "sys.argv=sys.argv[1:]\nrunpy.run_path(sys.argv[0],run_name='__main__')")
    resumed = tmp_path/"resumed"
    subprocess.run([sys.executable,"-c",bootstrap,str(HERE/"console.py"),"--db",str(db),"--resume",
                    str(dest/"app.ticket"),"--artifact-dir",str(resumed),"--keys","0"],check=True)
    trace, = resumed.glob("*/frames.jsonl")
    assert json.loads(trace.read_text())["pixel_0_0"]==17


def test_refuse_mutation_on_inspection_wrong_word_stale_or_failed_program(tmp_path,monkeypatch,streams):
    program,read,write = streams
    construct = FixtureModel([(program,"commit"),([64,513],"length")])
    editor = FixtureModel([(write,"commit"),(read,"commit"),(Edit(WRITE,4,7).words(),"commit"),(read,"commit")])
    monkeypatch.setattr(console,"load_native",lambda _,adapter:construct if adapter=="build" else editor)
    args = SimpleNamespace(db=tmp_path/"db",artifact_dir=tmp_path/"runs",backbone="fixture",adapter="build",
                           edit_adapter="edit", a=2,b=3,writable_offset=0,writable_bytes=4,max_tokens=256)
    view = console.Console(args)
    view.execute("new Create app")
    folder,ticket = view.folder,view.session.ticket
    version = view.session.request(Op.OBSERVE).version
    with pytest.raises(ValueError,match="committing"):
        view.execute("new Rejected attempt")
    assert view.folder == folder and view.session.ticket==ticket
    records = [json.loads(p.read_text()) for p in args.artifact_dir.glob("*/attempt.json")]
    assert sorted(r["installed"] for r in records)==[False,True]
    view.execute("inspect Read A")
    assert view.observation is None and view.session.request(Op.OBSERVE).version==version
    view.execute("inspect Read A")
    view.execute("modify Change the inspected word")
    assert view.observation is None and view.session.request(Op.OBSERVE).version==version
    view.execute("inspect Read A")
    view.session.request(Op.STEP,bytes([0]),version)
    view.execute("modify Change it now")
    assert len(editor.prompts)==4
    assert int.from_bytes(view.session.read(1,0,4),"little")==2
    records = [json.loads(s) for s in (folder/"controls.jsonl").read_text().splitlines()]
    assert "write during read" in records[0]["error"] and "different word" in records[2]["error"]
    assert "stale inspection" in records[-1]["error"]
