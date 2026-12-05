"""Mechanism regressions with synthetic SSA: strict comparisons, checked arithmetic and state."""
import argparse
import ctypes as C
from pathlib import Path
from tempfile import TemporaryDirectory
from experiments.native_modality_v10.bench.panel import graph
from experiments.native_modality_v10.learn.oracle import MAX,MIN
from experiments.native_modality_v10.learn.study import load,write
from experiments.native_modality_v11.search.native import Candidate,Probe,Stats,program
from experiments.native_modality_v11.study.oracle import candidate_answer
from .historical import Engine,Result

Trace=C.CFUNCTYPE(C.c_int,C.c_void_p,C.c_int,C.POINTER(Probe),C.POINTER(Result))

def selected(engine,graphs,asked=(),review=False):
    candidates=(Candidate*len(graphs))(*(Candidate(program(rows),1,i+1) for i,rows in enumerate(graphs)))
    alive=(C.c_int*len(graphs))(*range(len(graphs)))
    old=(Probe*len(asked))(*(Probe(*q) for q in asked))
    observed=[]
    @Trace
    def trial(_context,index,q,result):
        raw=tuple(getattr(q.contents,k) for k,_ in Probe._fields_)
        got=candidate_answer(graphs[index],raw)
        observed.append((index,raw,got));result[0]=Result(*got);return 0
    f=engine.lib.v12_choose
    f.argtypes=[C.POINTER(Candidate),C.c_int,C.POINTER(C.c_int),C.c_int,C.POINTER(Probe),C.c_int,
                C.c_int,C.c_int,Trace,C.c_void_p,C.POINTER(Probe),C.POINTER(Stats),C.POINTER(C.c_int)]
    out=Probe();s=Stats();active=C.c_int()
    status=f(candidates,len(graphs),alive,len(graphs),old,len(old),32,review,trial,None,
             C.byref(out),C.byref(s),C.byref(active))
    assert status>=0 and s.probes==32 and s.executions==len(graphs)*32
    q=tuple(getattr(out,k) for k,_ in Probe._fields_) if status else None
    assert q not in asked
    return q,active.value,observed

def run():
    case=dict(prompt="unlabelled readings",prior_slot0=None)
    with TemporaryDirectory() as work:
        engine=Engine(Path(work))
        lt=graph("x y < x 0 ?");le=graph("y x < 0 x ?")
        # A nonzero equality value separates strict from inclusive without overflow.
        q,r,seen=selected(engine,[lt,le]);assert not r and q[0]==q[1] and q[0]!=0
        assert candidate_answer(lt,q)!=candidate_answer(le,q)
        single,r,_=selected(engine,[lt],review=True)
        assert r and single[0]==single[1]
        other,r,_=selected(engine,[lt],[single],True);assert r and other!=single
        lhs=graph("x y + acc +");rhs=graph("x y acc + +")
        ov,_,_=selected(engine,[lhs,rhs]);ovres=[candidate_answer(p,ov) for p in (lhs,rhs)]
        assert ovres[0]!=ovres[1] and {v[0] for v in ovres}=={0,6}
        fold,event=graph("acc x +"),graph("last x +")
        _,_,seen=selected(engine,[fold,event])
        kinds={a[1][4] for a in seen};assert kinds=={0,1,2}
        seq=(2,3,0,0,1,5)
        assert candidate_answer(fold,seq)!=(candidate_answer(event,seq))
        c=[dict(source=1,rank=1,rows=graph("x y +"))]
        answer=((6,2,11,7,0,0),(0,4))
        assert candidate_answer(c[0]["rows"],answer[0])!=answer[1]
        new,cost=engine.generate(5,1,c,case,[answer])
        assert new and all(x["source"]==9 and x["origin"] for x in new)
        subtract=graph("x y -")
        points=[(x,y,3,7,0,0) for x,y in [(-3,4),(1,5),(0,0),(MIN,1),(MAX,-1)]]
        assert any(all(candidate_answer(x["rows"],p)==candidate_answer(subtract,p) for p in points) for x in new)
        deterministic,work=engine.generate(6,0,[],case,[])
        repeated,again=engine.generate(6,0,[],dict(prompt="completely different",prior_slot0=None),[])
        assert repeated==deterministic and work==again and len(repeated)==16
        return dict(equality_witness=q,consensus_challenge=single,next_challenge=other,overflow_witness=ov,
                    overflow_results=ovres,sequence_kinds=sorted(kinds),corrected_absent_parent=True,
                    repairs=len(new),guided_cost=cost,model_free_prompt_invariance=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",required=True,type=Path)
    p.add_argument("--check",action="store_true");a=p.parse_args();d=run()
    if a.check:
        import json
        assert json.loads(json.dumps(d))==load(a.out)
    else:write(a.out,d)
    print(d)
