"""Portable host binding for the same integer disagreement search linked into the guest."""
import ctypes as C
from functools import lru_cache
import os
from pathlib import Path
import platform
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parent
class Program(C.Structure):
    _fields_=[("n",C.c_int),("rows",(C.c_int*4)*16)]
class Candidate(C.Structure):
    _fields_=[("p",Program),("source",C.c_int),("rank",C.c_int)]
class Probe(C.Structure):
    _fields_=[(k,C.c_int) for k in ("x","y","acc","last","kind","next")]
class Stats(C.Structure):
    _fields_=[(k,C.c_int) for k in ("probes","executions","separated_pairs","live_pairs","distinct")]
def program(rows):
    if len(rows)>16:raise ValueError("program quota")
    p=Program();p.n=len(rows)
    for i,r in enumerate(rows):p.rows[i][:]=r
    return p
@lru_cache(maxsize=1)
def library():
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"choose.so"
        flags=["-dynamiclib","-fuse-ld=lld"] if platform.system()=="Darwin" else ["-shared"]
        subprocess.run([os.environ.get("CC","clang"),"-O2","-fPIC",*flags,"-I",ROOT.parents[1]/"native_modality_v10/machine",
                        ROOT/"choose.c",ROOT/"reference.c","-o",path],check=True)
        lib=C.CDLL(str(path))
    lib.v11_host_choose.argtypes=[C.POINTER(Candidate),C.c_int,C.POINTER(C.c_int),C.c_int,C.c_int,C.c_int,
                                   C.POINTER(Probe),C.c_int,C.POINTER(Program),C.POINTER(Probe),C.POINTER(Stats)]
    return lib
def choose(programs,alive,method=2,budget=32,asked=(),callee=None):
    if isinstance(method,str):method={"random":0,"boundary":1,"best":2,"max":2}[method]
    arr=(Candidate*len(programs))()
    for i,r in enumerate(programs):
        arr[i].p=program(r["rows"] if isinstance(r,dict) else r)
    ids=(C.c_int*len(alive))(*alive);history=(Probe*len(asked))(*(Probe(*q) for q in asked))
    p=Probe();s=Stats();other=program(callee) if callee else None
    status=library().v11_host_choose(arr,len(arr),ids,len(ids),method,budget,history,len(history),
                                     C.byref(other) if other else None,C.byref(p),C.byref(s))
    if status<0:raise ValueError("invalid candidate search arguments")
    return (tuple(getattr(p,k) for k,_ in p._fields_) if status else None),{k:getattr(s,k) for k,_ in s._fields_}
