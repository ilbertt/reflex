"""Instrument a fresh numerical model -> installed program -> owned worker -> verified bytes."""
from contextlib import ExitStack
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import time
from unittest.mock import patch
import torch
from . import suite,worker
from .legacy_image import image_factory
from .pool import RealPool,Job
from .schedule_abi import PolicyDevice,E
from .scheduler import load_emitter,Lexical

def audit(scheduler,v5):
    selected=json.loads((scheduler/"selection.json").read_text())["selected"]
    emit=load_emitter(scheduler/selected)
    c=suite.cases("live")[0];cat=suite.catalog(c)
    factory,provenance=image_factory(v5)
    program=factory(3,2);job=Job(1,2,0,program,b"abcdef",1000)
    binary=worker.prepare();pool=RealPool(cat,slots=1)
    popen=subprocess.Popen;commands=[];wire=[]
    actual_step=PolicyDevice.step
    def numerical_step(self,p):
        if type(p) not in (tuple,list) or any(type(x) is not int for x in p):raise AssertionError("non-numerical model action")
        result=actual_step(self,p)
        if any(not isinstance(x,int) for x in result):raise AssertionError("non-numerical device receipt")
        commands.append(list(p));return result
    def owned(args,*a,**kw):
        if args!=[str(binary)] or kw.get("shell") or kw.get("cwd")!="/" or kw.get("close_fds") is not True:
            raise AssertionError("unexpected launcher")
        inp=kw["stdin"];pos=inp.tell();raw=inp.read();inp.seek(pos)
        if worker.HEADER.unpack_from(raw)[0]!=worker.IN_MAGIC:raise AssertionError("invalid worker input")
        if raw!=worker._wire(program,job.payload,worker.Limits(cpu_ms=1500,wall_ms=3000,output_bytes=1<<20)):
            raise AssertionError("unexpected worker program")
        wire.append(hashlib.sha256(raw).hexdigest());return popen(args,*a,**kw)
    try:
        # The catalog and validated passive model weights exist before this entry point.
        # Avoid invoking any oracle/fixture verification until after dispatch.
        with ExitStack() as stack:
            for obj,names in ((Lexical,("encode","parse")),(json,("dumps","loads","dump","load")),
                              (pickle,("dumps","loads")),(os,("system",)),(suite,("teacher","reference"))):
                for name in names:stack.enter_context(patch.object(obj,name,side_effect=AssertionError("textual/teacher route "+name)))
            stack.enter_context(patch.object(PolicyDevice,"step",new=numerical_step))
            stack.enter_context(patch.object(subprocess,"Popen",new=owned))
            # The explicitly specified wording is the predeclared canonical control.
            p,g=emit(suite.wording(c.law,0),cat,0)
            rc=pool.install(p)
            if not rc["ok"]:raise AssertionError("policy did not install")
            pool.submit(job);pool.dispatch(E.ARRIVAL)
            stop=time.monotonic()+3
            while pool.active and time.monotonic()<stop:
                for event,jid in pool.sample():pool.dispatch(event,jid)
                time.sleep(.001)
        if job.output!=b"ac" or len(wire)!=1:raise AssertionError("wrong real output")
        return dict(model=selected,prompt=suite.wording(c.law,0),model_packets=p,wire_at_device=commands,worker_inputs_sha256=wire,
                    compiler_outside_guard=True,permitted_launch="one prebuilt fixed worker executable, no shell",
                    blocked=["assembly encoding/parsing","JSON encoding/decoding","pickle","shell","offline teacher","reference policy"],
                    result_hex=job.output.hex(),expected_hex=b"ac".hex(),model_calls=1,worker_launches=1,program=program,
                    source_graph=provenance["body"],original_v5_record=provenance["source_record_sha256"])
    finally:pool.close()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--scheduler",type=Path,required=True);p.add_argument("--v5",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
    a.out.write_text(json.dumps(audit(a.scheduler,a.v5),indent=2,sort_keys=True)+"\n")
