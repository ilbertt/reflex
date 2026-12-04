"""Cross-check every selected caller instruction against the native decoder ABI."""
import argparse
import ctypes as C
from pathlib import Path
import tempfile
import numpy as np
from experiments.native_modality_v9.abi.objects import extract,Quad
from .features import read
from .native_audit import library,Program
from .study import load,write


def run(root):
    selected=load(root/"link/summary.json")["selected"]
    feats=read(root/"link/features.npz")
    rec=load(root/f"link/{selected}.json.gz")
    report={}
    with tempfile.TemporaryDirectory() as tmp:
        api=library(root,Path(tmp),True)
        for group,records in rec.items():
            n=0
            for r in records:
                x=np.ascontiguousarray(feats[r["prompt"]][0],np.float32)
                objects=extract(r["prompt"])
                inp=(Quad*len(objects))(*(Quad(*v) for v in objects))
                p=Program();f=C.c_float()
                status=api.v10_decode(3,x.ctypes.data_as(C.POINTER(C.c_float)),len(x),inp,len(objects),C.byref(p),C.byref(f))
                rows=None if status else [list(v) for v in p.rows[:p.n]]
                assert rows==r["rows"],r["id"]
                n+=1
            report[group]=n
    return dict(selected=selected,streams_exact=report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True);p.add_argument("--check",action="store_true")
    a=p.parse_args();result=run(a.root);path=a.root/"link/native-audit.json"
    if a.check:assert result==load(path)
    else:write(path,result)
    print(result)
