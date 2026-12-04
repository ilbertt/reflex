"""Offline-only hidden behavioral tests. Neither labels nor generated test points enter the synthesizer."""
from functools import lru_cache
import hashlib
import itertools
import random

from experiments.native_modality_v10.learn.oracle import typed, value

MIN,MAX=-(1<<31),(1<<31)-1


def run_probe(fn,q):
    """Apply exactly the same six numerical observation fields as the guest ABI."""
    x,y,acc,last,kind,nxt=q
    result=fn(x,y,acc,last)
    if result is None:return (6,0)
    if kind==1:result=fn(nxt,y,result,last)
    elif kind==2:result=fn(nxt,y,acc,result)
    elif kind!=0:raise ValueError("unknown probe kind")
    return (6,0) if result is None else (0,int(result))


def target_answer(case,q):
    from ..bench.panel import answer
    try:
        return run_probe(lambda *args:answer(case,*args),q)
    except ValueError:
        if case["ambiguous"]:return None
        raise


def candidate_answer(program,q,callee=None):
    if not program or not typed(program,callee):return (7,0)
    return run_probe(lambda *args:value(program,*args,callee),q)


def hidden_probes(case):
    seed=int.from_bytes(hashlib.sha256(("v11-hidden/"+case["group"]).encode("utf-8")).digest()[:8],"big")
    rng=random.Random(seed)
    q=[]
    q.extend([tuple([r,r,0,0,0,0]) for r in (MIN,-32768,-1,0,1,32767,MAX)])
    q.extend([(MAX,1,0,1,0,0),(MIN,1,-1,1,0,0),(MIN,-1,0,0,0,0),(46341,1,MIN,0,0,0),
              (-1,MAX,MAX,MIN,0,0),(2,-3,MAX,MIN,1,-3),(5,5,0,MAX,2,7)])
    for c in case.get("constants",()):
        if not isinstance(c,int):continue
        for n in (c-1,c,c+1):
            if MIN<=n<=MAX:q.extend([(n,1,-3,9,0,0),(2,n,-4,7,0,0)])
    for i in range(96):
        x,y,a,last,nxt=(rng.randint(-80,80) for _ in range(5))
        q.append((x,y,a,last,0 if i<64 else 1 if i<80 else 2,nxt))
    return list(dict.fromkeys(q))


class Judge:
    def __init__(self,case):
        self.case=case
        self.callee=case.get("prior_slot0")
        self.probes=hidden_probes(case)
        self.answers=[] if case["ambiguous"] else [target_answer(case,q) for q in self.probes]
        self.sequences=[]
        if not case["ambiguous"]:
            rng=random.Random(int.from_bytes(hashlib.sha256(("long/"+case["group"]).encode()).digest()[:8],"big"))
            for k in range(12):
                xs=[rng.randint(-30,30) for _ in range(3+k%8)]
                if k==0:xs=[-9,-1,0,1,4,7,12]
                self.sequences.append((xs,rng.randint(-6,6),rng.randint(-9,9)))
        self.cache={}

    def assess(self,program):
        if program is None or not program:
            return dict(exact=False,probes=0,first_error=None)
        key=tuple(map(tuple,program))
        if key in self.cache:return self.cache[key]
        if self.case["ambiguous"] or not typed(program,self.callee):
            return dict(exact=False,probes=0,first_error="unrequested or invalid program")
        first=None
        trials=0
        for q,want in zip(self.probes,self.answers,strict=True):
            actual=candidate_answer(program,q,self.callee)
            if actual!=want and first is None:first=dict(probe=list(q),expected=list(want),actual=list(actual))
            trials+=1
        # A collection operation commits LAST once after the complete fold; event/single
        # invocations commit on each successful result and retain state on overflow.
        from ..bench.panel import answer
        for xs,y,start_last in self.sequences:
            expected=actual=0;ref_last=last=start_last
            for x in xs:
                expect=answer(self.case,x,y,expected if self.case["fold"] else 0,ref_last)
                got=value(program,x,y,actual if self.case["fold"] else 0,last,self.callee)
                trials+=1
                if got!=expect and first is None:first=dict(sequence=xs,y=y,initial_last=start_last,at=x,expected=expect,actual=got)
                if self.case["fold"]:
                    if got is None or expect is None:break
                    expected=expect;actual=got
                else:
                    if expect is not None:ref_last=expect
                    if got is not None:last=got
        result=dict(exact=first is None,probes=trials,first_error=first)
        self.cache[key]=result
        return result
