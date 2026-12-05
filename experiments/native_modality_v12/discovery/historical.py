"""Blind historical validation on v10 prompts and v11 model beams, before fresh v12 scoring."""
import argparse
from collections import Counter
import ctypes as C
from pathlib import Path
import platform
import subprocess
import tempfile

from experiments.native_modality_v9.abi.objects import extract
from experiments.native_modality_v10.bench.panel import cases
from experiments.native_modality_v10.learn.oracle import evaluate,typed,value
from experiments.native_modality_v10.learn.study import load,write
from experiments.native_modality_v11.search.native import Candidate,Probe,Program,program
from experiments.native_modality_v11.study.oracle import candidate_answer


class Result(C.Structure):
    _fields_=[("status",C.c_int),("value",C.c_int)]
class Label(C.Structure):
    _fields_=[("q",Probe),("r",Result)]
class Cost(C.Structure):
    _fields_=[(k,C.c_int) for k in ("attempts","trials","valid","complete")]
class Family(C.Structure):
    _fields_=[(k,C.c_int) for k in ("method","ls","lr","rs","rr","node","other")]
Observe=C.CFUNCTYPE(C.c_int,C.c_void_p,C.POINTER(Program),C.POINTER(Probe),C.POINTER(Result))
HERE=Path(__file__).resolve().parent
def unpack(p):
    return [list(row) for row in p.rows[:p.n]]

class Engine:
    def __init__(self,tmp):
        lib=tmp/"engine.so"
        flags=["-dynamiclib","-fuse-ld=lld"] if platform.system()=="Darwin" else ["-shared"]
        exps=HERE.parents[1]
        subprocess.run(["clang","-O2","-fPIC",*flags,"-I",exps/"native_modality_v10/machine",
                        "-I",exps/"native_modality_v11",HERE/"engine.c",HERE/"probes.c","-o",lib],check=True)
        self.lib=C.CDLL(str(lib))
        self.lib.v12_propose.argtypes=[C.c_int,C.c_int,C.POINTER(Candidate),C.c_int,C.POINTER(C.c_int),C.c_int,
            C.c_int,C.POINTER(Label),C.c_int,Observe,C.c_void_p,C.POINTER(Candidate),C.c_int,C.POINTER(Cost)]
        self.lib.v12_origin.argtypes=[C.c_int,C.POINTER(Family)]

    def generate(self,policy,wave,roots,case,replies):
        pri=case.get("prior_slot0")
        literals=list(dict.fromkeys([0,1]+[o[1] for o in extract(case["prompt"]) if o[0]==1 and o[2]>=0]))[:32]
        arr=(Candidate*len(roots))(*(Candidate(program(r["rows"]),r["source"],r["rank"]) for r in roots))
        labels=(Label*len(replies))(*(Label(Probe(*q),Result(*a)) for q,a in replies))
        out=(Candidate*32)();cost=Cost();bad=[]
        @Observe
        def obs(_,c,q,result):
            try:
                probe=tuple(getattr(q.contents,k) for k,_ in Probe._fields_)
                r=candidate_answer(unpack(c.contents),probe,pri)
                result[0]=Result(*r);return 0
            except Exception as exc:
                bad.append(exc);return -1
        n=self.lib.v12_propose(policy,wave,arr,len(roots),(C.c_int*len(literals))(*literals),len(literals),
                               int(bool(pri)),labels,len(replies),obs,None,out,32 if wave else 16,C.byref(cost))
        assert not bad and cost.attempts<=768 and cost.trials<=2304
        offered=[]
        for c in out[:n]:
            rows=unpack(c.p);f=Family()
            assert typed(rows,pri) and rows not in [r["rows"] for r in offered]
            origin=None
            if c.source>=7:
                assert self.lib.v12_origin(c.rank,C.byref(f))
                origin={k:getattr(f,k) for k,_ in Family._fields_}
            offered.append(dict(source=c.source,rank=c.rank,rows=rows,origin=origin))
            if wave and policy>=4:
                assert all(candidate_answer(rows,q,pri)==a for q,a in replies)
        return offered,{k:getattr(cost,k) for k,_ in Cost._fields_}


def run(archives):
    old={r["id"]:r for r in load(archives/"v10-candidates.json.gz")}
    origins={r["id"]:r for r in load(archives/"candidate-origin-and-outputs.json.gz")}
    totals={};records=[]
    with tempfile.TemporaryDirectory() as tmp:
        engine=Engine(Path(tmp))
        for case in cases():
            if case["ambiguous"]:continue
            key=case["id"];prior=case.get("prior_slot0");r=old[key]
            raw=origins[key]["waves"]["revision"]["parents"]
            main=[dict(source=c["source"],rank=c["rank"],rows=c["rows"]) for c in r["initial"]]
            direct=sorted([p for p in raw if p["source"] in (2,3) and p["rows"]],key=lambda p:(p["rank"],p["source"]))
            det,cost0=engine.generate(6,0,[],case,[])
            probe=(-2,3,7,5,0,0)
            witness=r.get("oracle_disjoint_single_probe")
            answer=(probe,candidate_answer(case["rows"],probe,prior))
            # The stronger special control uses a historical oracle-chosen point.
            # Only the single numerical reply enters the search.
            arms=[("blind",3,main+direct,[]),("guided",5,main+direct,[answer]),("deterministic",6,det,[answer])]
            if witness is not None:
                arms.append(("v10_all_initial_wrong",5,main+direct,[(tuple(witness[:4])+(0,0),tuple(witness[4:]))]))
            row=dict(id=key,arms={},det_initial=det)
            for name,policy,roots,replies in arms:
                add,cost=engine.generate(policy,1,roots,case,replies)
                base=det if policy==6 else main
                found=[i for i,c in enumerate(base+add) if evaluate(c["rows"],case)["exact"]]
                best=dict(initial=any(i<len(base) for i in found),after=bool(found),first=(found[0]+1 if found else None))
                row["arms"][name]=dict(**best,candidates=add,cost=cost,replies=replies)
                stats=totals.setdefault(name,Counter())
                stats.update(dict(goals=1,initial=best["initial"],after=best["after"],recovered=best["after"] and not best["initial"],**cost))
            records.append(row)
    return dict(validation="historical v10 paired phrasings; fixed v11 heads",summary=totals),records

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v11-gen",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    p.add_argument("--check",action="store_true");args=p.parse_args()
    summary,records=run(args.v11_gen)
    args.out.mkdir(exist_ok=True,parents=True)
    for name,obj in [("historical.json",summary),("historical-candidates.json.gz",records)]:
        path=args.out/name
        if args.check:
            import json
            assert load(path)==json.loads(json.dumps(obj))
        else:write(path,obj)
    print(summary)
