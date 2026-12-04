"""Preserve confirmed numerical memory through process exit using an opaque local QEMU migration file."""
import argparse
import hashlib
import json
from pathlib import Path
import selectors
import socket
import subprocess
import tempfile
import time
from ..machine.transport import Terminal
from .experiment import read,write
from .guest import transaction,select
from .oracle import candidate_answer,target_answer
from ..bench.panel import cases

class Monitor:
    def __init__(self,path):
        self.socket=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
        self.socket.settimeout(10)
        self.socket.connect(str(path));self.io=self.socket.makefile("rwb")
        assert "QMP" in json.loads(self.io.readline())
        self.run("qmp_capabilities")

    def run(self,cmd,**arguments):
        self.io.write(json.dumps(dict(execute=cmd,arguments=arguments)).encode()+b"\n");self.io.flush()
        while True:
            msg=json.loads(self.io.readline())
            if "error" in msg:raise ValueError(msg["error"])
            if "return" in msg:return msg["return"]

    def close(self):
        self.io.close();self.socket.close()

class Machine(Terminal):
    def __init__(self,image,path,restore=None):
        super().__init__(image,timeout=60)
        self.path=path;self.restore=restore
        self.command += ["-qmp","unix:"+str(path)+",server=on,wait=off"]
        if restore:self.command += ["-incoming","file:"+str(restore)]

    def __enter__(self):
        if not self.restore:return super().__enter__()
        self.errors=tempfile.TemporaryFile();self.selector=selectors.DefaultSelector()
        self.start=time.monotonic_ns()
        self.process=subprocess.Popen(self.command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.errors,bufsize=0)
        self.selector.register(self.process.stdout,selectors.EVENT_READ)
        try:
            deadline=time.monotonic()+60
            while not self.path.exists():
                if self.process.poll() is not None:raise EOFError("restoring emulator exited")
                if time.monotonic()>deadline:raise TimeoutError("local QMP startup")
                time.sleep(.025)
            monitor=Monitor(self.path)
            try:
                while monitor.run("query-status")["status"]!="running":
                    if time.monotonic()>deadline:raise TimeoutError("incoming migration")
                    time.sleep(.025)
            finally:monitor.close()
            return self
        except BaseException:
            self.__exit__(None,None,None);raise

def capture(t,path):
    mon=Monitor(t.path)
    try:
        # QEMU opens this file itself. No shell is involved in migration transport.
        mon.run("migrate",uri="file:"+str(path))
        deadline=time.monotonic()+100
        while time.monotonic()<deadline:
            result=mon.run("query-migrate")
            if result["status"]=="completed":return
            if result["status"] in ("failed","cancelled"):raise ValueError(result.get("error-desc",result["status"]))
            time.sleep(.05)
        raise TimeoutError("local disk migration")
    finally:mon.close()

def snapshot(g):
    memory=g.request("/memory");state=g.request("/inspect")
    return dict(object=select(memory,"MEMORY_OBJECT"),constraints=select(memory,"CONSTRAINT"),
                state=select(state,"STATE"),forwards=select(memory,"DONE")[0][4])

def stage(image,out,store,replay=False):
    if store.exists():raise FileExistsError("choose a new path for the opaque machine checkpoint")
    store.parent.mkdir(exist_ok=True,parents=True)
    square=[[1,0,0,0],[1,0,0,0],[8,0,1,0]]
    r=read(out/"comparisons.json.gz")[0];case=cases()[0];text=r["prompt"];assert r["id"]==case["id"]
    with tempfile.TemporaryDirectory() as work:
        with Machine(image,Path(work)/"old.sock") as before:
            before.request("/use 1")
            s=transaction(before,"Square x.",lambda q:candidate_answer(square,q));assert s["selected"]
            assert select(before.request("/run -7 0"),"RESULT")[0][3]==49
            before.request("/use 0")
            p=transaction(before,"Square x.",lambda q:candidate_answer(square,q));assert p["selected"]
            p=transaction(before,"/replace "+text,lambda q:target_answer(case,q));assert p["selected"]
            assert select(before.request(text),"REUSE")
            initial=snapshot(before);assert initial["constraints"] and initial["object"][0][6]==5
            capture(before,store)
        assert before.process.poll() is not None
        with Machine(image,Path(work)/"new.sock",store) as after:
            assert before.process.pid!=after.process.pid
            recovered=snapshot(after);assert recovered==initial
            rep=after.request(text);assert select(rep,"REUSE") and select(rep,"DONE")[0][4]==initial["forwards"]
            after_exec=[]
            for x,y in [(-3,6),(4,-2),(7,1)]:
                wanted=target_answer(case,(x,y,0,recovered["state"][0][2],0,0))[1]
                res=after.request(f"/run {x} {y}");v=select(res,"RESULT")[0]
                assert v[0]==0 and v[3]==wanted and v[6]==initial["forwards"]
                recovered["state"][0][2]=wanted;after_exec.append(v[3])
            # This explicit human change contradicts a recorded result, even if an alternative
            # matching the revised profile cannot immediately be installed.
            old=initial["constraints"][0];new_value=0 if old[-2] or old[-1] else 1
            invalid=after.request(f"/correct 0 {new_value}");assert select(invalid,"INVALIDATED")
            assert select(after.request("/run 2 3"),"RESULT")[0][0]!=0
            undo=after.request("/rollback");assert select(undo,"ROLLBACK")
            assert select(after.request("Square x."),"REUSE")
            assert select(after.request("/run 11 0"),"RESULT")[0][3]==121
            after.request("/use 1");final=snapshot(after)
            assert final["state"][1]==initial["state"][1] and final["state"][1][2]==49
            assert select(after.request("/run -8 0"),"RESULT")[0][3]==64
            semantic=dict(saved=initial,recovered_memory=True,post_exit_exact_reuse=True,
                retained_results=after_exec,no_inference_on_reuse_or_run=True,contradiction_revoked=True,
                rollback_reused=True,rollback_square=121,unrelated_state=final["state"][1],unrelated_followup=64)
            transcripts=[before.transcript,after.transcript]
    with store.open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
    receipt=dict(mode="opaque local QEMU machine checkpoint; original process terminated before restored process launched",
                 semantic=semantic,bytes=store.stat().st_size,sha256=sha,transcripts=transcripts)
    if replay:assert semantic==read(out/"checkpoint.json.gz")["semantic"]
    else:write(out/"checkpoint.json.gz",receipt)
    print(semantic,store.stat().st_size,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("image","out","checkpoint"):p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--replay",action="store_true")
    a=p.parse_args();stage(a.image,a.out,a.checkpoint,a.replay)
