"""Call the same ranked native synthesis implementation used inside the guest."""
import ctypes as C
from pathlib import Path
import platform
import shutil
import subprocess

import numpy as np

from experiments.native_modality_v9.abi.objects import extract,Quad
from experiments.native_modality_v10.learn.native_audit import Program
from experiments.native_modality_v10.learn.features import encode as encode_prompts,read as read_features
from experiments.native_modality_v10.learn.oracle import value
from experiments.native_modality_v10.learn.study import Readout

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
class Candidate(C.Structure):
    _fields_=[("p",Program),("source",C.c_int),("rank",C.c_int)]
Callback=C.CFUNCTYPE(C.c_int,C.POINTER(Program),C.c_void_p)
FloatPtr=C.POINTER(C.c_float)

def rows(p):
    return [list(row) for row in p.rows[:p.n]]

class Generator:
    def __init__(self,ev10,features,tmp):
        ev10=Path(ev10);self.learn=ev10/"learn" if (ev10/"learn").is_dir() else ev10
        self.features=features;tmp=Path(tmp).resolve();tmp.mkdir(exist_ok=True,parents=True)
        self.ref={arm:Readout(self.learn,arm) for arm in ("foundation","compact","distilled")}
        mac=platform.system()=="Darwin";asm=[]
        files=[(self.learn/"foundation.bin","foundation","v10_foundation_head"),
               (self.learn/"compact.bin","compact","v10_compact_head"),
               (self.learn/"distilled.bin","distilled","v10_distill_head"),
               (self.learn/"link/head.bin","caller","v10_link_head")]
        for src,name,symbol in files:
            shutil.copyfile(src,tmp/(name+".bin"))
            sym=("_" if mac else "")+symbol
            asm.extend([".section __TEXT,__const" if mac else ".section .rodata",".balign 64",".globl "+sym,sym+":",f'.incbin "{name}.bin"'])
        (tmp/"params.S").write_text("\n".join(asm)+"\n")
        dest=tmp/"generator.so"
        inc=ROOT/"experiments/native_modality_v10/machine"
        flags=["-dynamiclib","-fuse-ld=lld"] if mac else ["-shared","-lm"]
        subprocess.run(["clang","-O2","-ffp-contract=off","-fno-math-errno","-fPIC","-DV10_LINK_HEAD","-I",str(inc),*flags,
                        str(HERE/"candidates.c"),"params.S","-o",str(dest)],cwd=tmp,check=True)
        self.lib=C.CDLL(str(dest))
        self.lib.v11_from_features.argtypes=[C.c_int,FloatPtr,FloatPtr,C.POINTER(Quad),C.c_int,C.c_int,C.POINTER(Candidate),C.c_int,Callback,C.c_void_p]
        self.lib.v11_parent.argtypes=[C.c_int,C.c_int,C.POINTER(Program)]
        self.lib.v11_edit_origin.argtypes=[C.c_int,C.POINTER(C.c_int)]
        self.last_stats={}

    def parents(self):
        """Numerical programs before editing or response filtering, including declines."""
        result={}
        for source in (1,2,3):
            for rank in range(1,33):
                p=Program()
                if not self.lib.v11_parent(source,rank,C.byref(p)):break
                result[(source,rank)]=rows(p)
        return result

    def edit_origin(self,rank):
        """Two (source, beam rank, edited node) triples for the latest generation."""
        trace=(C.c_int*6)()
        if not self.lib.v11_edit_origin(rank,trace):raise ValueError(rank)
        return list(trace[:3]),list(trace[3:])

    def greedy(self,text,arm="compact"):
        q,c,_=self.features[text]
        return self.ref[arm](text,q,c)

    def generate(self,text,caller,wave,cap,answers=(),callee=None):
        if not (1<=cap<=48 and wave in (0,1)):raise ValueError((cap,wave))
        if len(answers)>3:raise ValueError("answer budget")
        q,c,_=self.features[text]
        q,c=np.ascontiguousarray(q,np.float32),np.ascontiguousarray(c,np.float32)
        assert q.shape==(288,) and c.shape==(1154,)
        objs=extract(text);bank=(Quad*len(objs))(*(Quad(*r) for r in objs))
        out=(Candidate*48)();trial_count=0;failures=[]
        @Callback
        def accepts(ptr,_):
            nonlocal trial_count
            try:
                code=rows(ptr.contents)
                for x,y,acc,last,status,result in answers:
                    got=value(code,x,y,acc,last,callee)
                    trial_count+=1
                    if status!=(6 if got is None else 0) or (status==0 and result!=got):return 0
                return 1
            except Exception as exc:
                failures.append(exc);return 0
        n=self.lib.v11_from_features(wave,c.ctypes.data_as(FloatPtr),q.ctypes.data_as(FloatPtr),bank,len(objs),int(bool(caller)),out,cap,
                                    accepts if wave and answers else Callback(),None)
        if failures:raise failures[0]
        self.last_stats=dict(compact=1,foundation=wave,executions=trial_count,edits_considered=self.lib.v11_attempts())
        return [dict(rows=rows(item.p),source=item.source,rank=item.rank) for item in out[:n]]
