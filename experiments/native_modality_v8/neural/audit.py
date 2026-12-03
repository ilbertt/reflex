"""Fresh reference inference and full numerical-stage comparison with the freestanding C port."""
import argparse
import ctypes
import gzip
import json
from pathlib import Path
import platform
import subprocess
import tempfile
import numpy as np
from experiments.native_modality_v7.learning.model import Emitter, hidden, language, observed_numbers
from experiments.native_modality_v7.edits.model import Editor
from experiments.native_modality_v7.lifecycle.device import LifecycleDevice
from .export import export

class Packet(ctypes.Structure):
    _fields_=[("n", ctypes.c_int),("a",ctypes.c_int*6)]

class Graph(ctypes.Structure):
    _fields_=[("n",ctypes.c_int),("nodes",Packet*32),("returns",ctypes.c_int*4)]

class Output(ctypes.Structure):
    _fields_=[("n",ctypes.c_int),("packets",Packet*48)]


def graph(device):
    g=Graph()
    g.n=len(device.program.nodes)
    for i,node in enumerate(device.program.nodes):
        g.nodes[i].n=len(node)
        g.nodes[i].a[:len(node)]=node
    g.returns[:]=device.program.returns
    return g


def reference(model,prompt,revision,prior=None):
    """Return all five tensors along the fresh host reference path and raw numerical emissions."""
    weights=model.w
    editor=isinstance(model,Editor)
    x=language(prompt,1 if editor else revision,weights)
    h=hidden(x,weights["projection"])
    y=h @ weights["intent" if editor else "readout"]
    bank=observed_numbers(prompt)
    pointer=[]
    if bank:
        candidates=np.vstack([feature for _,feature in bank])
        projected=np.maximum(0.,candidates @ weights["literal_proj" if editor else "ptr_projection"])
        pointer=np.c_[projected,np.ones(len(bank),np.float32)] @ weights["literal" if editor else "ptr_weights"]
    packets=model(prompt,prior) if editor else model(prompt,revision)[0]
    return [x[:1024],x,h.ravel(),y.ravel(),np.asarray(pointer,np.float32).ravel()], packets


def bind_native(dest,v7,constructor=None):
    export(v7,dest,constructor)
    darwin=platform.system()=="Darwin"
    sym="_v8_weights" if darwin else "v8_weights"
    # Relative incbin path keeps user-supplied filesystem paths out of assembler source.
    (dest/"params.S").write_text((".section __TEXT,__const" if darwin else ".section .rodata")+"\n.balign 16\n.globl "+sym+"\n"+sym+':\n.incbin "weights.bin"\n')
    src=Path(__file__).parent.resolve()
    lib=dest/"v8-neural.so"
    sdk=Path("/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk")
    native_sdk=["-isysroot",str(sdk)] if darwin and sdk.is_dir() else []
    subprocess.run(["/usr/bin/clang" if darwin else "clang",*native_sdk,"-O2","-ffp-contract=off","-fno-math-errno","-fPIC",
                    "-dynamiclib" if darwin else "-shared","-I.",str(src/"features.c"),
                    str(src/"hash.c"),str(src/"inference.c"),"params.S","-o",str(lib)],cwd=dest,check=True)
    api=ctypes.CDLL(str(lib))
    api.v8_infer.argtypes=[ctypes.c_char_p,ctypes.c_int,ctypes.c_int,ctypes.POINTER(Graph),ctypes.POINTER(Output)]
    api.v8_infer.restype=ctypes.c_int
    api.v8_stage.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_uint)]
    api.v8_stage.restype=ctypes.POINTER(ctypes.c_float)
    return api


def readgz(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def evaluate(v7,dest):
    ctor=Emitter(v7/"learning/typed-42")
    editor=Editor(v7/"edits/editor-42")
    api=bind_native(dest,v7)
    rows=[]
    def case(group,index,model,prompt,rev,prior,archived,good):
        expected,commands=reference(model,prompt,rev,prior)
        inp=graph(prior) if prior else None
        out=Output()
        status=api.v8_infer(prompt.encode("ascii"),int(prior is not None),rev,
                            ctypes.byref(inp) if inp else None,ctypes.byref(out))
        packets=[list(p.a[:p.n]) for p in out.packets[:out.n]]
        deltas=[]
        for i,arr in enumerate(expected):
            n=ctypes.c_uint(); ptr=api.v8_stage(i,ctypes.byref(n))
            if n.value!=len(arr):raise ValueError((index,i,len(arr),n.value))
            got=np.ctypeslib.as_array(ptr,shape=(n.value,))
            deltas.append(float(np.max(np.abs(got-arr),initial=0)))
        assert commands==archived,(index,"host failed archive replay")
        rows.append(dict(group=group,id=index,prompt=prompt,revision=rev,prior_packets=prior.program.nodes if prior else None,
                         archived_semantic_pass=good,host_packets=commands,port_packets=packets,
                         exact=commands==packets,status=status,stage_max_abs_error=deltas))
    for split in ("test","validation"):
        for r in readgz(v7/f"learning/typed-42/{split}.json.gz"):
            case(split,r["id"],ctor,r["prompt"],r["revision"],None,r["packets"],r["score"]["exact"])
    for r in readgz(v7/"edits/editor-42.json.gz"):
        dev,_=LifecycleDevice().transaction(r["prior"])
        case("edits",r["id"]+"-"+str(r["leg"]),editor,r["prompt"],1,dev,r["emitted"],r["exact"])
    summary={}
    for group in ("test","validation","edits"):
        subset=[s for s in rows if s["group"]==group]
        summary[group]=dict(cases=len(subset),packet_matches=sum(r["exact"] for r in subset),
                           intended=sum(r["archived_semantic_pass"] for r in subset),
                           max_abs_by_stage=np.max([r["stage_max_abs_error"] for r in subset],axis=0).tolist())
    return summary,rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v7",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        summary,rows=evaluate(a.v7.resolve(),Path(d))
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/"neural-native.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    (a.out/"neural-native-records.json.gz").write_bytes(gzip.compress(json.dumps(rows,sort_keys=True,separators=(",",":")).encode(),mtime=0))
    print(json.dumps(summary,indent=2),flush=True)
    assert all(v["packet_matches"]==v["cases"] and max(v["max_abs_by_stage"])<.0005 for v in summary.values())
