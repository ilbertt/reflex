"""Verify retained records and compiled behavior after full emulator process exit."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from experiments.native_modality_v11.study.checkpoint import Machine as Base,capture
from .sealed import apply
from .transport import Terminal,command
from .lifetime import select

class Machine(Base):
    def __init__(self,image,path,restore=None):
        super().__init__(image,path,restore)
        self.command=command(image)+self.command[self.command.index("-qmp"):]
    def __enter__(self):
        if self.restore:return super().__enter__()
        return Terminal.__enter__(self)

def stable(t):
    snap=[]
    tags={"STATE","MEMORY_OBJECT","OP_META","OP_PIN","COUNTEREXAMPLE","CONSTRAINT","CELL_META","CELL_EVIDENCE","CELL_EVIDENCE_Y","CELL_REJECTED","DATA","I32S","RECORD_Y"}
    for cmd in ("/inspect","/use 0","/memory","/use 1","/memory","/use 2","/memory","/use 3","/memory","/use 1","/cell 0","/get 0"):
        snap.extend(r for r in t.request(cmd) if r.split(" ",1)[0] in tags)
    return snap
def run(image,script,store,out):
    if store.exists():raise FileExistsError(store)
    with tempfile.TemporaryDirectory() as work:
        with Machine(image,Path(work)/"before") as before:
            apply(before,script);snap=stable(before);capture(before,store)
        assert before.process.poll() is not None
        with Machine(image,Path(work)/"after",store) as after:
            assert before.process.pid!=after.process.pid
            recovered=stable(after);assert recovered==snap
            initial=select(after.request("/memory"),"DONE")[0][4]
            rows=after.request("/append 0 -4 -3");event=select(rows,"CELL_EVENT")[0]
            assert event[2:4]==[0,2] and event[-1]==initial,event
            assert select(after.request("/get 0"),"RECORD_Y")[0][-1]==-3
    with store.open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
    out.write_text(json.dumps(dict(completed=True,transport="QEMU migration",checkpoint_sha256=sha,checkpoint_bytes=store.stat().st_size,
        before_pid=before.process.pid,after_pid=after.process.pid,snapshot=snap,recovered=recovered,new_event=event,
        first_trace=before.transcript,restored_trace=after.transcript),indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("image","script","store","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.image,a.script,a.store,a.out)
