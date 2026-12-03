"""Call exactly the freestanding tokenizer and quantized transformer on the host CPU."""
import ctypes as C
from pathlib import Path
import platform
import subprocess
import numpy as np

HERE=Path(__file__).parent.resolve()
F32=C.POINTER(C.c_float)
I32=C.POINTER(C.c_int)


def build(export,out):
    out.mkdir(exist_ok=True,parents=True)
    export=export.resolve()
    darwin=platform.system()=="Darwin"
    prefix="_" if darwin else ""
    section=".section __TEXT,__const" if darwin else ".section .rodata"
    asm=[]
    for symbol,file in (("lm_weights","weights.bin"),("lm_vocab","vocab.bin")):
        asm.extend([section,".balign 64",f".globl {prefix}{symbol}",prefix+symbol+":",f'.incbin "{file}"'])
    assembly=out.resolve()/"lm-weights.S"
    assembly.write_text("\n".join(asm)+"\n")
    lib=out.resolve()/"reflex9-lm.so"
    args=["clang","-O3","-march=native","-ffp-contract=off","-fno-math-errno","-fPIC"]
    args+=["-dynamiclib","-fuse-ld=lld"] if darwin else ["-shared","-lm"]
    subprocess.run([*args,"-I",str(export),str(HERE/"lm.c"),str(HERE/"bpe.c"),str(assembly),"-o",str(lib)],check=True,cwd=export)
    return lib


class Native:
    def __init__(self,lib):
        self.api=C.CDLL(str(Path(lib).resolve()))
        a=self.api
        a.lm_encode.argtypes=[C.c_char_p,I32,C.c_int]
        a.lm_forward.argtypes=[I32,C.c_int,F32,F32]
        a.lm_offset.argtypes=[C.c_int]
        a.lm_tap.argtypes=[C.c_int,I32];a.lm_tap.restype=F32
        a.lm_vocab_logit.argtypes=[F32,C.c_int];a.lm_vocab_logit.restype=C.c_float
        a.lm_prenorm.argtypes=[C.c_int];a.lm_prenorm.restype=F32
        a.lm_ffn_input.argtypes=[C.c_int];a.lm_ffn_input.restype=F32
        a.lm_final_norm.restype=F32
        a.lm_rms_eps.restype=C.c_float
        self.dim=a.lm_dim();self.ffn_width=a.lm_ffn_width();self.eps=a.lm_rms_eps()
        self.gain=np.ctypeslib.as_array(a.lm_final_norm(),shape=(self.dim,)).copy()
    def features(self,text):
        a=self.api
        buf=np.zeros(a.lm_context(),np.int32)
        n=a.lm_encode(text.encode("ascii"),buf.ctypes.data_as(I32),len(buf))
        if n<1:raise ValueError("input quota")
        ids=buf[:n].copy()
        ends=np.asarray([a.lm_offset(i) for i in range(n)],dtype=np.int32)
        hidden=np.zeros((n,self.dim),np.float32)
        last=np.zeros(self.dim,np.float32)
        status=a.lm_forward(ids.ctypes.data_as(I32),n,last.ctypes.data_as(F32),hidden.ctypes.data_as(F32))
        if status:raise ValueError(status)
        assert np.array_equal(last,hidden[-1])
        def collect(getter,width):
            return np.stack([np.ctypeslib.as_array(getter(i),shape=(width,)) for i in range(n)]).copy()
        return dict(ids=ids,ends=ends,hidden=hidden,ffn=collect(a.lm_ffn_input,self.ffn_width),prenorm=collect(a.lm_prenorm,self.dim))
    def tap(self,id):
        n=C.c_int();ptr=self.api.lm_tap(id,C.byref(n))
        return np.ctypeslib.as_array(ptr,shape=(n.value,)).copy()
    def word_logit(self,last,id):
        return self.api.lm_vocab_logit(last.ctypes.data_as(F32),id)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();print(build(a.export,a.out))
