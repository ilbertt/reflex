"""Exact CPU oracle using the freestanding guest LM kernels AND the same compiled native head."""
import argparse
import ctypes as C
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import numpy as np
from experiments.native_modality_v9.infer.native import Native,F32,I32
from experiments.native_modality_v9.abi.objects import extract
from experiments.native_modality_v9.bench.panel import cases
from .behavior import compare
from .dataset import load_json
from .study import aggregate,check_write


def load_head(library,blob,tmp):
    darwin=platform.system()=="Darwin"
    symbol="_v9_head_weights" if darwin else "v9_head_weights"
    section=".section __TEXT,__const" if darwin else ".section .rodata"
    asm=tmp/"head.S"
    shutil.copyfile(blob,tmp/"head.bin")
    asm.write_text(f'{section}\n.balign 64\n.globl {symbol}\n{symbol}:\n.incbin "head.bin"\n')
    src=Path(__file__).resolve().parent
    target=tmp/"v9_head.so"
    args=["clang","-O2","-ffp-contract=off","-fno-math-errno","-fPIC"]
    args+=["-dynamiclib","-fuse-ld=lld"] if darwin else ["-shared"]
    subprocess.run([*args,"-I",str(src.parent/"infer"),str(src/"head.c"),str(asm),str(library.resolve()),
                    "-o",str(target)],cwd=tmp,check=True)
    fn=C.CDLL(str(target))
    fn.v9_score.argtypes=[F32,C.c_int,C.c_int,I32,I32,C.c_int,I32,C.c_int,I32]
    fn.v9_score_legal.argtypes=[F32,C.c_int,C.c_int,I32,I32,C.c_int,I32,C.c_int,C.c_uint,I32]
    fn.v9_head_stage.argtypes=[C.c_int,C.POINTER(C.c_uint)]
    fn.v9_head_stage.restype=F32
    return fn


def predict(head,states,ends,objs,prior,feedback,active,legal):
    data=np.asarray(objs,dtype=np.int32,order="C")
    state=np.asarray(prior,np.int32)
    output=np.zeros((2,3),np.int32)
    n,d=states.shape
    args=(states.ctypes.data_as(F32),n,d,ends.ctypes.data_as(I32),
          data.ctypes.data_as(I32),len(objs),state.ctypes.data_as(I32),feedback)
    count=head.v9_score_legal(*args,active,output.ctypes.data_as(I32)) if legal else head.v9_score(*args,output.ctypes.data_as(I32))
    stages=[]
    for idx in range(3):
        length=C.c_uint()
        pointer=head.v9_head_stage(idx,C.byref(length))
        stages.append(np.ctypeslib.as_array(pointer,shape=(length.value,)).tolist())
    return output[:count].tolist(),stages


def record(library,out,dest,replay):
    lm=Native(library)
    chosen=load_json(out/"selection.json")["selected"]
    high=load_json(out/chosen/"held.json.gz")
    with tempfile.TemporaryDirectory() as scratch:
        head=load_head(library,out/"head.bin",Path(scratch))
        records={False:[],True:[]}
        input_cases=cases()
        for row in input_cases:
            feat=lm.features(row["prompt"]);objs=extract(row["prompt"])
            kw=[head,feat["hidden"],feat["ends"],objs,row["prior"]]
            for legal in (False,True):
                actions,logits=predict(*kw,0,row["active"],legal)
                v=compare(row,objs,actions);requested=len(actions)==1 and actions[0][0]==0
                fb=1 if requested else -v["status"] if v["status"] not in (0,6) else 0
                new,second_logits=predict(*kw,fb,row["active"],legal) if fb else (actions,None)
                records[legal].append(dict(id=row["id"],group=row["group"],prompt=row["prompt"],
                    prior=row["prior"],active=row["active"],objects=objs,ids=feat["ids"].tolist(),ends=feat["ends"].tolist(),
                    first=actions,second=new if fb else None,logits=logits,second_logits=second_logits,
                    one_shot=v,interactive=compare(row,objs,new),feedback=fb,inspected=requested,passes=1+int(bool(fb))))
    report={}
    for mode,name in ((False,"raw"),(True,"legal")):
        rec=records[mode]
        report[name]=aggregate(rec)
        if not mode:
            report[name]["simulated_quant_packet_matches"]=sum(r["first"]==q["first"] for r,q in zip(rec,high,strict=True))
        check_write(dest/f"native-{name}.json.gz",rec,replay)
    check_write(dest/"native-summary.json",report,replay)
    print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    p.add_argument("--dest",required=True,type=Path);p.add_argument("--replay",action="store_true")
    a=p.parse_args();a.dest.mkdir(exist_ok=True,parents=True)
    record(a.library,a.out,a.dest,a.replay)
