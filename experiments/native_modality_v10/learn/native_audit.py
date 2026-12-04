"""Call the same native numerical readouts used by the guest and verify all emitted values."""
import argparse
import ctypes as C
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import numpy as np
from experiments.native_modality_v9.abi.objects import extract,Quad
from .features import read
from .corpus import cases
from .model import ARMS
from .study import load, Readout,write


class Program(C.Structure):
    _fields_=[("n",C.c_int),("rows",(C.c_int*4)*16)]


def library(root,out,link=False):
    mac=platform.system()=="Darwin"
    suffix=".section __TEXT,__const" if mac else ".section .rodata"
    asm=[]
    assets=[(root/(arm+".bin"),arm+".bin",sym) for arm,sym in zip(ARMS,("v10_foundation_head","v10_compact_head","v10_distill_head"))]
    if link:assets.append((root/"link/head.bin","link.bin","v10_link_head"))
    for path,name,sym in assets:
        shutil.copyfile(path,out/name)
        sym=("_" if mac else "")+sym
        asm.extend([suffix,".balign 64",".globl "+sym,sym+":",'.incbin "'+name+'"'])
    (out/"assets.S").write_text("\n".join(asm)+"\n")
    lib=out/"heads.so"
    src=Path(__file__).resolve().parent
    flags=["-dynamiclib","-fuse-ld=lld"] if mac else ["-shared","-lm"]
    if link:flags.append("-DV10_LINK_HEAD")
    subprocess.run(["clang","-O2","-ffp-contract=off","-fno-math-errno","-fPIC",*flags,
                    str(src/"decode.c"),str(out/"assets.S"),"-o",str(lib)],cwd=out,check=True)
    obj=C.CDLL(str(lib))
    obj.v10_decode.argtypes=[C.c_int,C.POINTER(C.c_float),C.c_int,C.POINTER(Quad),C.c_int,C.POINTER(Program),C.POINTER(C.c_float)]
    return obj


def check(root,held,output):
    r=[]
    with tempfile.TemporaryDirectory() as tmp:
        obj=library(root,Path(tmp))
        for split,rows in [("train",cases("train")),("dev",cases("dev")),("held",load(held))]:
            data=read(root/("held-features.npz" if split=="held" else "support-features.npz"))
            for k,arm in enumerate(ARMS):
                ref=Readout(root,arm)
                delta=0.
                for case in rows:
                    text=case["prompt"];q,c,_=data[text];x=np.ascontiguousarray(q if k==0 else c,np.float32)
                    gold=ref(text,q,c);objects=extract(text);bank=(Quad*len(objects))(*(Quad(*v) for v in objects))
                    p=Program();m=C.c_float()
                    rc=obj.v10_decode(k,x.ctypes.data_as(C.POINTER(C.c_float)),len(x),bank,len(objects),C.byref(p),C.byref(m))
                    code=None if rc else [list(v) for v in p.rows[:p.n]]
                    if code!=gold["rows"]:raise AssertionError((arm,case["id"],code,gold["rows"]))
                    delta=max(delta,abs(m.value-gold["confidence"]))
                r.append(dict(split=split,arm=arm,n=len(rows),all_rows_match=True,max_abs_confidence_delta=delta))
    write(output,r);print(r)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","held","out"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args();check(a.root,a.held,a.out)
