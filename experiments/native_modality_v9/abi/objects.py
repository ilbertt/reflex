"""Use the same bounded lexical/transaction implementation as the guest."""
import ctypes as C
from functools import lru_cache
import os
import platform
from pathlib import Path
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
Quad=C.c_int*4
class Row(C.Structure):
    _fields_=[("op",C.c_int),("field",C.c_int),("arg",C.c_int)]
class State(C.Structure):
    _fields_=[("revision",C.c_int),("active",C.c_int),("value",C.c_int*5)]
class Action(C.Structure):
    _fields_=[("revision",C.c_int),("n",C.c_int),("count",C.c_int),("rows",Row*2),("objects",Quad*48)]


@lru_cache(maxsize=1)
def library():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"abi.so"
        linker=["-dynamiclib","-fuse-ld=lld"] if platform.system()=="Darwin" else ["-shared"]
        subprocess.run([os.environ.get("CC","clang"),"-O2",*linker,"-fPIC",str(HERE/"objects.c"),str(HERE/"apply.c"),"-o",str(path)],check=True)
        dll=C.CDLL(str(path))
    dll.v9_objects.argtypes=[C.c_char_p,C.POINTER(Quad),C.c_int]
    dll.v9_apply.argtypes=[C.POINTER(State),C.POINTER(Action),C.POINTER(State)]
    return dll


def extract(text):
    if "\0" in text: raise ValueError("embedded NUL")
    storage=(Quad*48)()
    n=library().v9_objects(text.encode("ascii"),storage,48)
    if n<0: raise ValueError(f"input object refusal {n}")
    return [list(row) for row in storage[:n]]


def apply(prior,active,revision,objects,rows,expected_revision=None):
    s=State(revision,active,(C.c_int*5)(*prior));out=State()
    a=Action()
    a.revision=revision if expected_revision is None else expected_revision
    a.n=len(rows);a.count=len(objects)
    for i,r in enumerate(rows[:2]):a.rows[i]=Row(*r)
    for i,r in enumerate(objects[:48]):a.objects[i]=Quad(*r)
    status=library().v9_apply(C.byref(s),C.byref(a),C.byref(out))
    return status,list(out.value),out.active,out.revision
