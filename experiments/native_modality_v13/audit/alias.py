"""Measure whether the deployed neural observation can distinguish different numerical programs."""
import argparse
import ctypes as C
from collections import defaultdict
import itertools
from pathlib import Path
import platform
import subprocess
import tempfile
from experiments.native_modality_v10.learn.oracle import value
from experiments.native_modality_v11.study.experiment import read,write
from ..guidance import train as fit
from .holdout import fingerprint

def run(history):
    here=Path(__file__).resolve().parents[1];exp=here.parent
    blocked=set(read(here/"guidance/blocked-rows.json"))
    with tempfile.TemporaryDirectory() as work:
        lib=Path(work)/"policy.so"
        flags=["-dynamiclib","-fuse-ld=lld"] if platform.system()=="Darwin" else ["-shared"]
        subprocess.run(["clang","-O2","-ffp-contract=off","-fPIC",*flags,"-I",exp/"native_modality_v11",
                        "-I",exp/"native_modality_v10/machine","-I",exp/"native_modality_v12/discovery",
                        here/"guidance/policy.c","-o",lib],check=True)
        so=C.CDLL(str(lib));func=so.v13_features;score=so.v13_score
        argtypes=[C.c_char_p,*([C.POINTER(C.c_int)]*3),C.c_int,C.c_int]
        func.argtypes=[*argtypes,C.POINTER(C.c_float)];score.argtypes=argtypes;score.restype=C.c_float
        def encode(text,rows,origin=None,answers=()):
            g=(C.c_int*65)(len(rows),*(x for r in rows for x in r))
            fam=(C.c_int*7)(*origin) if origin else None
            labs=(C.c_int*24)(*(x for r in answers for x in r));args=[text.encode(),g,fam,labs,len(answers),0]
            x=(C.c_float*122)();func(*args,x)
            return bytes(x),score(*args)
        examples=[]
        for a,b in ((1,2),(1,3),(1,4),(2,3),(2,4),(3,4)):
            lhs=[[a,0,0,0],[b,0,0,0],[7,0,1,0]]
            rhs=[[b,0,0,0],[a,0,0,0],[7,0,1,0]]
            f1,s1=encode("adjust the retained reading",lhs)
            f2,s2=encode("adjust the retained reading",rhs)
            point=[4,1,-2,7];u=value(lhs,*point);v=value(rhs,*point)
            assert f1==f2 and s1==s2 and u!=v
            examples.append(dict(left=lhs,right=rhs,probe=point,outputs=[u,v],same_score=s1))
        contexts=defaultdict(dict)
        for version,c,rows,origin,answers,y in fit.examples(history):
            if not rows or len(rows)>16 or fingerprint(rows) in blocked or fingerprint(c["rows"]) in blocked:continue
            if not fit.dev_group(fit.structure(c["rows"])):continue
            features,_=encode(c["prompt"],rows,origin,answers)
            context=(c["prompt"],tuple(map(tuple,answers)))
            identity=(fingerprint(rows),tuple(origin or ()),y)
            contexts[context][identity]=(features,y)
    comparable=aliasing=0;bad_groups=0
    for obs in contexts.values():
        hits=0
        for (f1,a),(f2,b) in itertools.combinations(obs.values(),2):
            if a==b:continue
            comparable+=1
            if f1==f2:hits+=1
        aliasing+=hits;bad_groups+=bool(hits)
    return dict(controlled_operand_swaps=examples,development_contexts=len(contexts),development_contexts_with_collision=bad_groups,
                distinct_utility_pairs=comparable,necessarily_tied_pairs=aliasing,
                note="Each comparison fixes prompt and available replies. A feature collision forces equal policy scores regardless of the trained weights. The broader sequence and reference are not exposed.")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--historical",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--check",action="store_true");a=p.parse_args()
    result=run(a.historical)
    if a.check:assert result==read(a.out)
    else:write(a.out,result)
    print({k:v for k,v in result.items() if k not in ("controlled_operand_swaps","note")})
