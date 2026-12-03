"""Paired warm/cold observations on the same Mac, with wall and virtual clock domains separate."""
import argparse
import ctypes
import gzip
import json
from pathlib import Path
import statistics
import tempfile
import time

from experiments.native_modality_v7.guest import Guest
from experiments.native_modality_v7.learning.model import Emitter
from experiments.native_modality_v7.edits.model import Editor,materialize
from experiments.native_modality_v7.lifecycle.device import LifecycleDevice
from .machine.transport import Terminal
from .demo import INITIAL,nums
from .neural.audit import bind_native,graph,Output
from .neural.guest_audit import macs

CLOCK=time.perf_counter_ns
PROMPT=INITIAL.replace("5000 ms","80 ms")
UPDATE="Set the maximum wait to 73 ms."
FIXTURE=(2,0,2,1,1,0,0,0,1,1,1)


def elapsed(start): return (CLOCK()-start)/1e6


def standalone(image):
    phases=[]
    with Terminal(image) as guest:
        for i,prompt in enumerate((PROMPT,UPDATE)):
            start=CLOCK()
            lines=guest.request(prompt)
            wall=elapsed(start)
            action=nums(lines,"ACTION")[0]
            assert nums(lines,"DONE")==[[0,i+1,i+1]]
            cycles=nums(lines,"TIMING")[0]
            values=[c/guest.cycles_per_ms for c in cycles]
            exec_ms=nums(lines,"EXEC")[0][0]/guest.cycles_per_ms
            phases.append(dict(encoding_ms=values[0],backbone_ms=values[1],decode_including_pointer_ms=values[2],
                               validate_compile_ms=values[3],guest_request_through_commit_ms=values[4],
                               first_score_ms=exec_ms,serial_roundtrip_through_decision_ms=wall,desired_age=action[3],
                               packets=nums(lines,"PACKET")))
            ev=nums([guest.wait_event()],"EVENT")[0]
            phases[-1].update(callback_eval_ms=ev[8]/guest.cycles_per_ms,
                              requested_wake_to_result_ms=ev[9]/guest.cycles_per_ms,
                              callback_lateness_ms=ev[9]/guest.cycles_per_ms-action[3],
                              callbacks_without_inference=int(ev[7]==i+1))
        memory=nums(guest.request("/inspect"),"MEMORY")[0]
        return dict(boot_ms=guest.boot_ns/1e6,virtual_tsc_per_ms=guest.cycles_per_ms,memory=memory,phases=phases)


def external(v7,constructor,editor,api):
    dev=LifecycleDevice()
    start=CLOCK()
    phases=[]
    with Guest(v7/"guest/reflex-v7.elf",abi=7) as guest:
        boot=elapsed(start)
        for i,prompt in enumerate((PROMPT,UPDATE)):
            start=CLOCK()
            if i:
                packets=editor(prompt,dev)
            else:
                packets,_=constructor(prompt,0)
            model_ms=elapsed(start)
            stream=materialize(dev,packets) if i else packets
            receipts=[guest.step(p) for p in stream]
            assert all(r[0]==0 for r in receipts)
            *action,handle=guest.observe(FIXTURE)
            wall=elapsed(start)
            _,event=guest.wait_event()
            assert handle and event[2]==i+1 and event[7]==(80,73)[i]
            prior=graph(dev) if i else None
            native=[]
            for _ in range(5):
                output=Output()
                tic=CLOCK()
                status=api.v8_infer(prompt.encode(),i,i,ctypes.byref(prior) if i else None,ctypes.byref(output))
                native.append(elapsed(tic))
                assert status==0 and [list(row.a[:row.n]) for row in output.packets[:output.n]]==packets
            op_count=macs(prompt,editor if i else constructor,dev if i else None)
            dev,_=dev.transaction(stream)
            phases.append(dict(numpy_model_ms=model_ms,native_port_ms=statistics.median(native),macs=op_count,
                               numeric_frames=len(stream)+1,serial_roundtrip_through_decision_ms=wall,packets=packets))
    return dict(boot_ms=boot,phases=phases)


def profile(v7,image,out):
    out.mkdir(parents=True,exist_ok=True)
    emitter=Emitter(v7/"learning/typed-42")
    editor=Editor(v7/"edits/editor-42")
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        api=bind_native(Path(tmp),v7)
        for i in range(7):
            row={}
            for arm in (("local","external") if i%2==0 else ("external","local")):
                row[arm]=standalone(image) if arm=="local" else external(v7,emitter,editor,api)
            assert all(a["packets"]==b["packets"] for a,b in zip(row["local"]["phases"],row["external"]["phases"]))
            rows.append(row)
    report=dict(paired_boots=len(rows))
    for arm in ("local","external"):
        take=lambda xs:round(statistics.median(xs),6)
        report[arm]=dict(boot_ms=take([r[arm]["boot_ms"] for r in rows]))
        for i,phase in enumerate(("create","edit")):
            observations=[r[arm]["phases"][i] for r in rows]
            report[arm][phase]={k:take([v[k] for v in observations]) for k in observations[0] if k!="packets"}
    (out/"performance.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    (out/"performance-records.json.gz").write_bytes(gzip.compress(json.dumps(rows,sort_keys=True).encode(),mtime=0))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("image","v7","out"): p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    profile(a.v7,a.image,a.out)
