"""Read back complete tensors and actual native program rows from the protected x86-64 guest."""
import argparse
import ctypes as C
import gzip
import json
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time

import numpy as np
from experiments.native_modality_v9.guest.transport import Terminal
from .audit import PROMPTS
from .native import Native,I32,F32


def ints(lines,tag):
    return [[int(x,0) for x in line.split()[1:]] for line in lines if line.startswith(tag+" ")]


class Head:
    def __init__(self,root,head,lib,out):
        dest=out/"native-head.so"
        mac=platform.system()=="Darwin"
        sym=("_" if mac else "")+"v9_head_weights"
        section=".section __TEXT,__const" if mac else ".section .rodata"
        asm=out/"head-weights.S"
        asm.write_text(f'{section}\n.balign 64\n.globl {sym}\n{sym}:\n.incbin "head.bin"\n')
        (out/"head.bin").symlink_to(head.resolve())
        kind=["-dynamiclib","-fuse-ld=lld"] if mac else ["-shared","-lm"]
        subprocess.run(["clang","-O2","-ffp-contract=off","-fno-math-errno","-fPIC",*kind,
                        "-I",str(root/"abi"),"-I",str(root/"learn"),"-I",str(root/"infer"),
                        str(root/"abi/objects.c"),str(root/"learn/head.c"),str(asm),str(lib.resolve()),"-o",str(dest)],
                       cwd=out,check=True)
        self.api=C.CDLL(str(dest))
        self.api.v9_score.argtypes=[F32,C.c_int,C.c_int,I32,I32,C.c_int,I32,C.c_int,I32]
        self.api.v9_objects.argtypes=[C.c_char_p,I32,C.c_int]
        self.api.v9_head_stage.argtypes=[C.c_int,C.POINTER(C.c_uint)]
        self.api.v9_head_stage.restype=F32
    def score(self,text,features,state):
        objects=np.zeros((48,4),np.int32)
        count=self.api.v9_objects(text.encode("ascii"),objects.ctypes.data_as(I32),48)
        assert count>=0
        out=np.zeros((2,3),np.int32)
        state=np.array(state,np.int32)
        h=features["hidden"];ends=features["ends"]
        n=self.api.v9_score(h.ctypes.data_as(F32),*h.shape,ends.ctypes.data_as(I32),objects.ctypes.data_as(I32),count,
                            state.ctypes.data_as(I32),0,out.ctypes.data_as(I32))
        return objects[:count].tolist(),out[:n].tolist()
    def stage(self,index):
        size=C.c_uint()
        pointer=self.api.v9_head_stage(index,C.byref(size))
        return np.ctypeslib.as_array(pointer,shape=(size.value,)).copy() if size.value else np.zeros(0,np.float32)


def compare(image,lib,head,out,root):
    native=Native(lib)
    out.mkdir(exist_ok=True,parents=True)
    records=[]
    with tempfile.TemporaryDirectory() as tmp, Terminal(image,timeout=300) as term:
        scorer=Head(root,head,lib,Path(tmp))
        for prompt in PROMPTS:
            before=ints(term.request("/inspect"),"STATE")[0]
            start=time.perf_counter_ns()
            modeled=native.features(prompt)
            objects,rows=scorer.score(prompt,modeled,before[2:])
            native_ns=time.perf_counter_ns()-start
            start=time.perf_counter_ns()
            lines=term.request("/one "+prompt)
            wall=time.perf_counter_ns()-start
            got=ints(lines,"ROW")
            assert got==rows,(prompt,got,rows)
            assert [r[1:] for r in ints(lines,"OBJECT")]==objects
            expected={0:modeled["ids"],1:modeled["hidden"][-1],2:modeled["prenorm"][-1],
                      3:modeled["ffn"][-1],**{10+i:scorer.stage(i) for i in range(3)},
                      **{20+i:native.tap(i) for i in range(3)}}
            captured={}
            errors={}
            for stage,arr in expected.items():
                values=np.array(term.stage(stage),np.float32)
                assert np.isfinite(values).all() and len(arr)==len(values)
                maximum=float(np.max(np.abs(values-arr),initial=0))
                errors[stage]=maximum
                captured[stage]=dict(guest=values.tolist(),native=arr.tolist())
            assert errors[0]==0 and max(errors.values())<.005,(prompt,errors)
            print(prompt,len(modeled["ids"]),round(wall/1e9,3),"s",got,max(errors.values()),flush=True)
            records.append(dict(prompt=prompt,before=before,rows=rows,lines=lines,stages=captured,
                                max_abs=errors,native_ns=native_ns,wall_ns=wall,tsc_per_ms=term.cycles_per_ms))
        boot=term.boot_ns
    times=[ints(r["lines"],"MODEL_PROFILE")[0] for r in records]
    report=dict(requests=len(records),all_rows_exact=True,all_typing_objects_exact=True,
                guest_boot_ms=boot/1e6,tokens=sum(int(v[4]) for v in times),
                biggest_absolute_difference=max(max(r["max_abs"].values()) for r in records),
                per_stage_max={str(s):max(r["max_abs"][s] for r in records) for s in records[0]["max_abs"]},
                median_native_ms=statistics.median(r["native_ns"]/1e6 for r in records),
                median_guest_wall_ms=statistics.median(r["wall_ns"]/1e6 for r in records),
                median_guest_neural_ms=statistics.median(t[2]/r["tsc_per_ms"] for t,r in zip(times,records)),
                fixture_status=[ints(r["lines"],"DONE")[0][0] for r in records])
    (out/"guest-lm.json.gz").write_bytes(gzip.compress(json.dumps(records,separators=(",",":"),sort_keys=True).encode(),mtime=0))
    (out/"guest-lm-summary.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("image","lib","head","out"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    a=p.parse_args();compare(a.image,a.lib,a.head,a.out,a.root.resolve())
