"""Independently run the guest's compact encoder, projection, cutoff and action head C on recorded pairs."""
import argparse
import ctypes as C
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import numpy as np
from experiments.native_modality_v9.abi.objects import extract,Quad
from experiments.native_modality_v10.learn.features import read
from experiments.native_modality_v10.learn.native_audit import library, Program
from experiments.native_modality_v10.learn.study import load,write
from experiments.native_modality_v10.router import study as routing

HERE=Path(__file__).parent.resolve()
F32=C.POINTER(C.c_float)


def compact_lib(tmp,compact,recall):
    ten=Path(routing.__file__).resolve().parents[1]
    neural=ten.parent/"native_modality_v8/neural"
    mac=platform.system()=="Darwin"
    prefix="_" if mac else ""
    section=".section __TEXT,__const" if mac else ".section .rodata"
    asm=[]
    for symbol,file in (("v8_weights",compact/"weights.bin"),("v10_recall",recall/"recall.bin")):
        name=symbol+".bin"
        shutil.copyfile(file,tmp/name)
        asm.extend([section,".balign 64",f".globl {prefix}{symbol}",prefix+symbol+":",f'.incbin "{name}"'])
    (tmp/"params.S").write_text("\n".join(asm)+"\n")
    flags=["-dynamiclib","-fuse-ld=lld"] if mac else ["-shared","-lm"]
    subprocess.run(["clang","-O2","-ffp-contract=off","-fno-math-errno","-fPIC",*flags,"-I",str(compact.resolve()),"-I",str(neural),
                    str(ten/"router/compact.c"),str(neural/"features.c"),str(neural/"hash.c"),str(HERE/"recall.c"),
                    "params.S","-o","combined.so"],cwd=tmp,check=True)
    lib=C.CDLL(str(tmp/"combined.so"))
    lib.v10_compact_features.argtypes=[C.c_char_p];lib.v10_compact_features.restype=F32
    lib.v10_signature.argtypes=[F32,F32];lib.v10_similar.argtypes=[F32,F32]
    lib.v10_cosine.argtypes=[F32,F32];lib.v10_cosine.restype=C.c_float
    return lib


def audit(root,info,compact):
    records=load(info/"records.json.gz")
    data={**read(root/"support-features.npz"),**read(root/"held-features.npz"),**read(info/"anchor-features.npz")}
    stats={}
    with tempfile.TemporaryDirectory() as work:
        work=Path(work)
        head=library(root,work);sig=compact_lib(work,compact,info)
        signatures={};anchors={}
        def encode(t):
            if t not in signatures:
                ptr=sig.v10_compact_features(t.encode())
                vec=np.empty(32,np.float32)
                assert ptr and not sig.v10_signature(ptr,vec.ctypes.data_as(F32))
                signatures[t]=vec
            return signatures[t].ctypes.data_as(F32)
        def decode(t):
            if t not in anchors:
                bank=extract(t);values=(Quad*len(bank))(*(Quad(*r) for r in bank))
                q=np.ascontiguousarray(data[t][0],np.float32)
                p=Program();confidence=C.c_float()
                ret=head.v10_decode(0,q.ctypes.data_as(F32),len(q),values,len(bank),C.byref(p),C.byref(confidence))
                anchors[t]=None if ret else [list(row) for row in p.rows[:p.n]]
            return anchors[t]
        for split in ("dev","held"):
            worst=0.;hits=0
            for r in records[split]:
                a,b=encode(r["anchor"]),encode(r["prompt"])
                cosine=sig.v10_cosine(a,b)
                actual=bool(sig.v10_similar(a,b) and r["operable"] and r["literals_match"])
                assert actual==r["recalled"] and decode(r["anchor"])==r["generated_anchor"]
                worst=max(worst,abs(cosine-r["cosine"]))
                hits+=actual
            assert worst<1e-4
            stats[split]=dict(pairs=len(records[split]),recall_matches=len(records[split]),anchor_emissions_match=len(records[split]),accepted=hits,max_abs_cosine_error=worst)
    return stats


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","recall","compact"):p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--out",type=Path);a=p.parse_args()
    result=audit(a.root,a.recall,a.compact)
    if a.out:write(a.out,result)
    print(result)
