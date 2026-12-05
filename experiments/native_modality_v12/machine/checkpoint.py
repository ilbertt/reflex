"""Resume the complete notebook in a new QEMU process from an opaque local migration file."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from experiments.native_modality_v11.study.checkpoint import Machine as PreviousMachine,capture
from .sealed import apply
from .transport import Terminal,command

class Machine(PreviousMachine):
    def __init__(self,image,path,restore=None):
        super().__init__(image,path,restore)
        self.command=command(image)+self.command[self.command.index("-qmp"):]
    def __enter__(self):
        if self.restore:return super().__enter__()
        return Terminal.__enter__(self)

def stable(t):
    rows=[]
    for cmd in ["/inspect","/memory","/cell 0","/cell 1","/get 0","/get 1"]:
        for line in t.request(cmd):
            if line.split(" ",1)[0] in {"STATE","MEMORY_OBJECT","OP_META","OP_PIN","COUNTEREXAMPLE","CONSTRAINT",
                                      "CELL_META","CELL_EVIDENCE","CELL_REJECTED","DATA","I32S"}:rows.append(line)
    return rows

def run(image,store,out):
    if store.exists():raise FileExistsError(store)
    store.parent.mkdir(parents=True,exist_ok=True)
    script=Path(__file__).with_name("sealed-composition.json")
    with tempfile.TemporaryDirectory() as work:
        with Machine(image,Path(work)/"first.sock") as before:
            apply(before,script);initial=stable(before)
            capture(before,store)
        assert before.process.poll() is not None
        with Machine(image,Path(work)/"next.sock",store) as after:
            assert before.process.pid!=after.process.pid
            recovered=stable(after);assert initial==recovered
            rows=after.request("Square the product of the two supplied readings.")
            assert any(row.startswith("REUSE ") for row in rows) and not any(row.startswith("GENERATE ") for row in rows)
            rows=after.request("/put 1 -3 -5");assert "I32S -3 -5" in rows
            after.request("/tick 1 30");event=after._line(5)
            assert event.startswith("CELL_EVENT ") and event.split()[3:5]==["0","225"],event
            assert "I32S 2 -3 4" in after.request("/get 0")
            log=after.transcript
    with store.open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
    data={"completed":True,"fresh_process":True,"storage_transport":"QEMU local migration file",
          "checkpoint_bytes":store.stat().st_size,"checkpoint_sha256":sha,"script_sha256":hashlib.sha256(script.read_bytes()).hexdigest(),
          "snapshot":initial,"restored":recovered,"resumed_event":event,"transcript":log}
    out.write_text(json.dumps(data,indent=2)+"\n");print("restored states and two data pads from opaque checkpoint",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--image",required=True,type=Path)
    p.add_argument("--store",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args();run(a.image,a.store,a.out)
