"""Reproduce the top-five candidate ordering in portable C with actual trained weights."""
import argparse
import ctypes as C
from pathlib import Path
import tempfile
import numpy as np
from experiments.native_modality_v9.abi.objects import extract,Quad
from .features import read
from .corpus import cases
from .model import ARMS
from .native_audit import library,Program
from .study import load, Readout,write
from .secondary import candidates,second,alternate_numeric


def check(root,output):
    result=[]
    with tempfile.TemporaryDirectory() as tmp:
        compiled=library(root,Path(tmp))
        fn=compiled.v10_candidates
        fn.argtypes=[C.c_int,C.POINTER(C.c_float),C.c_int,C.POINTER(Quad),C.c_int,C.c_int,C.POINTER(Program)]
        for split,rows in [("train",cases("train")),("dev",cases("dev")),("held",load(root/"held.json")),
                           ("secondary",second()+alternate_numeric())]:
            name="support" if split in ("train","dev") else split
            bank=read(root/(name+"-features.npz"))
            for k,arm in enumerate(ARMS[:2]):
                ref=Readout(root,arm)
                tested=0; mismatches=[]
                for row in rows:
                    text=row["prompt"];q,c,_=bank[text];x=np.ascontiguousarray(q if k==0 else c,"f")
                    objects=extract(text);args=(Quad*len(objects))(*(Quad(*v) for v in objects))
                    output_programs=(Program*5)()
                    n=fn(k,x.ctypes.data_as(C.POINTER(C.c_float)),len(x),args,len(objects),int(bool(row.get("prior_slot0"))),output_programs)
                    actual=[[list(r) for r in pr.rows[:pr.n]] for pr in output_programs[:n]]
                    expected=[o["rows"] for o in candidates(ref.w,ref.classes,x,objects,bool(row.get("prior_slot0")))]
                    tested+=len(expected)
                    if actual!=expected:mismatches.append(dict(id=row["id"],actual=actual,expected=expected))
                result.append(dict(split=split,arm=arm,n=len(rows),candidates=tested,mismatches=mismatches))
                print(split,arm,tested,len(mismatches),flush=True)
    write(output,result)
    assert not any(r["mismatches"] for r in result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();check(a.root,a.out)
