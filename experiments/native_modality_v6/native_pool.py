"""Use an import-free native scoring child as the actual decision source for real worker admission."""
import argparse
import ctypes
from dataclasses import replace
import gzip
import json
import os
from pathlib import Path
import platform
import resource
import select
import struct
import subprocess
import sys
import time
from . import native_cpu,suite
from .legacy_image import image_factory
from .pool import RealPool
from .pool_benchmark import execute,encode
from .schedule_abi import PolicyDevice

QUERY=struct.Struct("<9q")
ANSWER=struct.Struct("<3q")
ACK=struct.Struct("<4IQ") # magic, number of RX and WX mappings, uid, compilation nanoseconds
MAGIC=0x36524353

def serve():
    import wasmtime
    size=struct.unpack("<I",sys.stdin.buffer.read(4))[0]
    if not 0<size<=16384:raise ValueError("invalid input volume size")
    world=PolicyDevice.load(sys.stdin.buffer.read(size))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(5,6))
    if os.getuid()==0:
        os.setgroups([]);os.setgid(65534);os.setuid(65534)
    if os.getuid()==0:raise ValueError("requires unprivileged scorer")
    cfg=wasmtime.Config();cfg.strategy="cranelift";cfg.consume_fuel=True
    eng=wasmtime.Engine(cfg)
    t=time.perf_counter_ns();mod=wasmtime.Module(eng,native_cpu.compile_score(world.program));dt=time.perf_counter_ns()-t
    if mod.imports or len(mod.exports)!=1:raise ValueError("unexpected external capabilities")
    pages=native_cpu.permissions(mod);rx=sum("x" in p["protection"] for p in pages);wx=sum(all(k in p["protection"] for k in "wx") for p in pages)
    store=wasmtime.Store(eng);store.set_fuel(4_000_000)
    f=wasmtime.Instance(store,mod,[]).exports(store)["score"]
    os.write(1,ACK.pack(MAGIC,rx,wx,os.getuid(),dt))
    for _ in range(5000):
        raw=sys.stdin.buffer.read(QUERY.size)
        if not raw:return
        fields=QUERY.unpack(raw)
        if any(abs(x)>=(1<<31) for x in fields):raise ValueError("invalid observation")
        os.write(1,ANSWER.pack(*f(store,*fields)))
    raise ValueError("score query budget exhausted")

def response(p,size):
    data=b"";end=time.monotonic()+8
    while len(data)<size:
        if not select.select([p.stdout],[],[],max(0,end-time.monotonic()))[0]:raise TimeoutError("scorer deadline")
        chunk=os.read(p.stdout.fileno(),size-len(data))
        if not chunk:raise RuntimeError("native scoring child terminated")
        data+=chunk
    return data

def run(root,v5,engine_python):
    from .scheduler import load_emitter
    import torch
    torch.set_num_threads(1)
    name=json.loads((root/"selection.json").read_text())["selected"]
    emit=load_emitter(root/name/"adapter.safetensors")
    factory,origin=image_factory(v5)
    results=[]
    for form in ("literal","specified"):
        phases=[];images={}
        class NativeDispatch(RealPool):
            proc=None
            def stop_scorer(self):
                if self.proc is None:return
                self.proc.stdin.close()
                try:self.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
                self.proc.stdout.close();self.proc=None
            def install(self,packets):
                candidate=PolicyDevice.load(self.device.dump())
                expected=self.device.program.revision+1
                replies=[candidate.step(p) for p in packets]
                if not all(r[0]==0 for r in replies) or candidate.program.revision!=expected or candidate.draft is not None:
                    return super().install(packets)
                # Compile and establish W^X before changing the active policy or external store.
                next_proc=subprocess.Popen([engine_python,"-m","experiments.native_modality_v6.native_pool","--serve"],
                                           stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=0)
                try:
                    blob=candidate.dump()
                    next_proc.stdin.write(struct.pack("<I",len(blob))+blob)
                    magic,rx,wx,uid,cost=ACK.unpack(response(next_proc,ACK.size))
                    if magic!=MAGIC or rx<1 or wx or not uid:raise RuntimeError("unverified scorer")
                    receipt=super().install(packets)
                    if not receipt["ok"]:raise RuntimeError("score installation rejected")
                except BaseException:
                    next_proc.kill();next_proc.wait();next_proc.stdin.close();next_proc.stdout.close()
                    raise
                self.stop_scorer()
                self.proc=next_proc
                phases.append(dict(revision=expected,rx=rx,wx=wx,uid=uid,compile_ns=cost,queries=[]))
                images[expected]=blob
                return receipt
            def choice(self,fields):
                self.proc.stdin.write(QUERY.pack(*fields))
                result=ANSWER.unpack(response(self.proc,ANSWER.size))
                phases[-1]["queries"].append([list(fields),list(result)])
                return bool(result[0]),result[1],bool(result[2])
            def close(self):
                try:self.stop_scorer()
                finally:super().close()
        a,b=suite.cases("live")[:2]
        if form=="specified":
            a=replace(a,prompt=suite.wording(a.law,0));b=replace(b,prompt="Change the installed rule. "+suite.wording(b.law,0))
        p,meta,_=encode(emit,a,suite.catalog(a),0)
        trace=execute(a,543,None,p,emit=emit,new_case=b,fault=False,image_factory=factory,pool_type=NativeDispatch)
        for phase in phases:
            w=PolicyDevice.load(images[phase["revision"]])
            for fields,actual in phase["queries"]:
                if actual!=list(map(int,w.decide(fields))):raise ValueError("offline check differs from live native score")
        results.append(dict(form=form,case=trace,initial_packets=p,generation=meta,phases=phases))
    return dict(architecture=platform.machine(),selected=name,workload_source=origin,runs=results)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--serve",action="store_true");p.add_argument("--scheduler",type=Path);p.add_argument("--v5-evidence",type=Path)
    p.add_argument("--out",type=Path);p.add_argument("--engine-python",default=sys.executable);a=p.parse_args()
    if a.serve:serve()
    else:
        d=run(a.scheduler,a.v5_evidence,a.engine_python);a.out.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(a.out,"wt") as f:json.dump(d,f,separators=(",",":"))
        for r in d["runs"]:print(r["form"],r["case"]["counts"]["correct_outputs"],[len(p["queries"]) for p in r["phases"]],flush=True)
