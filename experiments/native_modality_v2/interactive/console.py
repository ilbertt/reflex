"""Use a native adapter to construct an application and personalize its live state."""
import argparse
import gc
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

V2 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(V2),str(V2.parent)]
from evaluation.run import V1, numeric_guard
from interactive.control import request_word
from native_modality_v1.terminal import Session, key_tape


def load_native(backbone, adapter):
    if not backbone or not adapter:
        raise ValueError("supply a backbone and the native adapter for this operation")
    from modeling import load_for_inference
    with patch("modeling.semantic_spelling",side_effect=ValueError("load a native export with bundled anchors")):
        return load_for_inference(backbone,adapter,"native")


class Console:
    def __init__(self,args):
        self.args = args
        args.artifact_dir.mkdir(parents=True,exist_ok=True)
        args.db.parent.mkdir(parents=True,exist_ok=True)
        self.session = Session(args.db)
        self.folder = None
        self.observation = None
        self.engine = self.loaded_adapter = None

    def model(self,adapter):
        if self.engine is None or adapter != self.loaded_adapter:
            self.engine = None
            gc.collect()
            self.engine = load_native(self.args.backbone,adapter)
            self.loaded_adapter = adapter
        return self.engine

    def new_folder(self):
        return Path(tempfile.mkdtemp(prefix="session-",dir=self.args.artifact_dir))

    def open(self,path):
        observed = self.session.resume(Path(path))
        self.folder = self.new_folder()
        self.observation = None
        print(f"Opened program {observed.program} at revision {observed.version}. Records in {self.folder}")

    def create(self,prompt):
        if not prompt.strip():
            raise ValueError("enter an application request")
        dest = self.new_folder()
        print(f"Generation record in {dest}")
        model = self.model(self.args.adapter)
        with numeric_guard(model):
            installed = self.session.new(model,prompt,self.args,dest)
        self.folder = dest
        self.observation = None
        print(f"Installed program {installed.program}. Ticket {dest/'app.ticket'}")

    def control(self,operation,request):
        if self.folder is None:
            raise ValueError("create or open an application first")
        if operation=="write" and self.observation is None:
            raise ValueError("inspect the word before modifying it")
        # Consume the old observation even when a new inspection or a write fails.
        prior, self.observation = self.observation, None
        record = {"request":request,"operation":operation,"ok":False,"applied":False}
        try:
            editor = self.model(self.args.edit_adapter)
            with numeric_guard(editor):
                record = request_word(editor,self.session,request,operation=operation,
                                      observation=prior if operation=="write" else None)
            if operation=="read" and record["ok"]:
                self.observation = record
            print(json.dumps(record))
        except Exception as exc:
            record["error"] = str(exc)
            raise
        finally:
            with (self.folder/"controls.jsonl").open("a") as out:
                out.write(json.dumps(record)+"\n")

    def step(self,keys):
        if self.folder is None:
            raise ValueError("create or open an application first")
        tape = key_tape(keys or "0",None)
        self.observation = None
        self.session.steps(tape,self.folder)

    def execute(self,line):
        command, _, rest = line.strip().partition(" ")
        if command in ("exit","quit"):
            return False
        if not command:
            return True
        if command=="open":
            self.open(rest)
        elif command=="step":
            self.step(rest)
        elif command=="inspect":
            self.control("read",rest)
        elif command in ("modify","edit"):
            self.control("write",rest)
        elif command=="pixel":
            x,y = (int(s,0) for s in rest.split())
            print(f"{self.session.pixel(x,y):#010x}")
        elif command=="new" or self.folder is None:
            self.create(rest if command=="new" else line)
        else:
            self.control("write",line)
        return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db",type=Path,default=Path(".runs/interactive.sqlite"))
    parser.add_argument("--artifact-dir",type=Path,default=Path(".runs/interactive"))
    parser.add_argument("--resume",type=Path,help="private ticket from a previous installation")
    parser.add_argument("--keys",help="with --resume, run a key-mask sequence and exit without loading a model")
    parser.add_argument("--backbone",help="local Qwen backbone path")
    parser.add_argument("--adapter",type=Path,help="exported numerical construction adapter")
    parser.add_argument("--edit-adapter",type=Path,default=V1/"adapters/edit.safetensors")
    parser.add_argument("--grant-word",type=int,help="grant writes to this aligned arena byte offset at creation")
    parser.add_argument("--a",type=lambda s:int(s,0),default=0)
    parser.add_argument("--b",type=lambda s:int(s,0),default=0)
    parser.add_argument("--max-tokens",type=int,default=256)
    args = parser.parse_args(argv)
    if args.resume is not None and not args.db.is_file():
        parser.error("--resume requires the original application database")
    if args.keys is not None and args.resume is None:
        parser.error("--keys requires --resume")
    if args.grant_word is not None and (args.grant_word % 4 or not 0 <= args.grant_word <= 65532):
        parser.error("--grant-word requires an aligned arena byte offset between 0 and 65532")
    if not (0 <= args.a < 2**32 and 0 <= args.b < 2**32 and 1 <= args.max_tokens <= 65536):
        parser.error("initial words must fit u32 and the response budget must be 1..65536")
    args.writable_offset = args.grant_word or 0
    args.writable_bytes = 4 if args.grant_word is not None else 0
    console = Console(args)
    if args.resume:
        console.open(args.resume)
    if args.keys is not None:
        console.step(args.keys)
        return
    print("Enter an application request or use new REQUEST, open TICKET, step KEYS, "
          "pixel X Y, inspect REQUEST, modify REQUEST or quit.")
    while True:
        try:
            if not console.execute(input("reflex> ")):
                break
        except (ValueError,OSError,RuntimeError) as exc:
            print(exc)
        except (EOFError,KeyboardInterrupt):
            break


if __name__=="__main__":
    main()
