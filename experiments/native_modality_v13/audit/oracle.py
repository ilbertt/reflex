"""Privileged branch selection over the production primitive families. Host diagnostic only."""
import ctypes as C
from collections import Counter
import hashlib
from pathlib import Path
import platform
import subprocess
import tempfile

from experiments.native_modality_v11.search.native import Program,program
from experiments.native_modality_v12.discovery.historical import unpack
from experiments.native_modality_v10.learn.oracle import value
from experiments.native_modality_v9.abi.objects import extract

PROBES=[(1,2,0,0),(-3,4,7,-2),(0,-1,-1,3),(3,3,1,-1),(7,0,2,5),
        (-1,1,-5,9),(2147483647,1,7,-2),(-2147483648,-1,0,0),(46341,2,0,3),
        (0,0,0,0),(5,5,-4,4),(2,-3,8,7)]

class Branch:
    def __init__(self,dirpath):
        here=Path(__file__).resolve().parent
        exps=here.parents[1];lib=dirpath/"oracle.so"
        flags=["-dynamiclib","-fuse-ld=lld"] if platform.system()=="Darwin" else ["-shared"]
        subprocess.run(["clang","-O2","-fPIC",*flags,"-I",exps/"native_modality_v11","-I",exps/"native_modality_v10/machine",
                        here/"branch.c","-o",lib],check=True)
        self.lib=C.CDLL(str(lib))
        self.step=self.lib.v13_oracle_step
        ptr=C.POINTER(Program)
        self.step.argtypes=[ptr,ptr,C.c_int,C.c_uint,C.POINTER(C.c_int),C.c_int,C.c_int,ptr]
        self.step.restype=C.c_int

    def mutate(self,lhs,rhs,family,seed,literals,callee):
        l=program(lhs);r=program(rhs);out=Program()
        buf=(C.c_int*len(literals))(*literals)
        if self.step(C.byref(l),C.byref(r),family,seed,buf,len(literals),int(bool(callee)),C.byref(out)):
            return unpack(out)
        return None

def key(rows):return tuple(map(tuple,rows))

def simulate(lib,roots,case,gold,independent_score,guided):
    pool=[key(r) for r in roots];seen=set(pool);initial=len(pool)
    callee=case.get("prior_slot0")
    literals=list(dict.fromkeys([0,1]+[x[1] for x in extract(case["prompt"]) if x[0]==1 and x[2]>=0]))[:32]
    wanted=[gold(*q) for q in PROBES]
    def distance(rows):
        errs=[]
        for q,w in zip(PROBES,wanted,strict=True):
            actual=value(rows,*q,callee)
            errs.append(0 if actual==w else 2**32 if w is None or actual is None else abs(actual-w))
        return (sum(e!=0 for e in errs),sum(errs))
    scores=[distance(p) for p in pool]
    passed=[independent_score(p) for p in pool]
    origin=[];work=Counter()
    for turn in range(768):
        if len(pool)-initial>=128 or work["construction_attempts"]>=768 or not pool:break
        # Both policies attempt one proposal in every family per round. The oracle can use
        # hidden behavior to choose which family result to expand next. All auditions count.
        if guided:
            front=sorted(range(len(pool)),key=lambda i:(*scores[i],i))[:8]
            parent=front[turn%len(front)]
        else:parent=turn%len(pool)
        donor=(turn*7+1)%len(pool)
        children=[]
        for family in range(11):
            if len(pool)-initial>=128 or work["construction_attempts"]>=768:break
            seed=1+int.from_bytes(hashlib.sha256(f"v13-oracle/{turn}/{family}".encode()).digest()[:4],"big")%0xfffffffe
            p=lib.mutate(pool[parent],pool[donor],family,seed,literals,callee)
            work["construction_attempts"]+=1
            if p is None or key(p) in seen:continue
            k=key(p);seen.add(k);pool.append(k)
            scores.append(distance(k));passed.append(independent_score(k))
            children.append(len(pool)-1);origin.append([parent,donor,family])
        if not children and turn>300:break
    first=next((i+1 for i,yes in enumerate(passed) if yes),None)
    return dict(initial=initial,initial_correct=any(passed[:initial]),first_correct=first,
                accepted=len(pool)-initial,construction_attempts=work["construction_attempts"],
                hidden_ranking_observations=(len(pool)*len(PROBES) if guided else 0),
                coverage={str(n):any(passed[:initial+n]) for n in (16,32,64,128)},
                pool=pool,origin=origin,scores=scores,passed=passed)
