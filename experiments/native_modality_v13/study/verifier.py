"""Offline behavior checks for checked signed arithmetic and state transitions."""
import random
from experiments.native_modality_v11.study.oracle import run_probe,candidate_answer
from experiments.native_modality_v10.learn.oracle import typed,value
from .panel import answer,LO,HI

def wanted(case,q):
    if case["ambiguous"]:return None
    return run_probe(lambda *args:answer(case,*args),q)

def probes(c):
    rng=random.Random("reflex13-locked/points/"+c["group"])
    visits=[]
    for op,k in [("random",0)]*64+[("fold-sequence",1)]*16+[("event-sequence",2)]*16:
        p=[rng.randint(-90,90) for _ in range(5)]
        visits.append((op,(*p[:4],k,p[4] if k else 0)))
    for n in (LO,LO+1,-7,-3,-1,0,1,2,3,4,6,7,46340,46341,HI-1,HI):
        visits.extend([("equal",(n,n,1,-1,0,0)),("signed",(n,-1,n,1,0,0)),
                       ("signed",(-1,n,0,n,0,0)),("fold-sequence",(n,1,0,-1,1,n)),
                       ("event-sequence",(n,n,-1,3,2,n))])
    for x,y in [(LO,LO),(HI,-1),(HI,1),(LO,1),(0,LO),(0,HI),(HI,HI-1),(LO+2,LO+1),(LO,-2),(-2,HI)]:
        visits.append(("order-overflow",(x,y,HI-1,LO+1,0,0)))
    for x,y,last in ((HI,1,1),(LO,-1,-1),(HI,0,-1),(LO,0,1),(HI,HI,HI),(LO,LO,LO),(0,0,HI),(-1,0,HI),(1,-1,LO)):
        visits.append(("checked-order",(x,y,HI,last,0,0)))
    for n in c["constants"]:
        for v in (n-1,n,n+1):visits.append(("threshold",(v,v,5,7,0,0)))
    return visits

class Judge:
    def __init__(self,c):
        self.c=c;self.callee=c["prior_slot0"];self.cache={};self.visits=probes(c)
        self.gold=[wanted(c,q) for _,q in self.visits]
        rng=random.Random("reflex13-locked/long/"+c["group"])
        self.seqs=[[],[0],[3,3,0,-3],[3,0,3,-3],[LO,HI,1],[HI,HI,-1]]
        self.seqs += [[rng.randint(-40,40) for _ in range(3+i%7)] for i in range(12)]
    def score(self,rows):
        if not rows or self.c["ambiguous"] or not typed(rows,self.callee):
            return dict(exact=False,test_count=0,errors={},first=None)
        key=tuple(map(tuple,rows))
        if key in self.cache:return self.cache[key]
        first=None;errors={};count=0
        def compare(kind,obs,got,expected):
            nonlocal first,count
            count+=1
            if got!=expected:
                errors[kind]=errors.get(kind,0)+1
                if first is None:first=dict(kind=kind,inputs=obs,actual=got,expected=expected)
        for (kind,q),want in zip(self.visits,self.gold,strict=True):
            compare(kind,q,candidate_answer(rows,q,self.callee),want)
        for seq in self.seqs:
            right=left=0;last=ref_last=-5
            for i,x in enumerate(seq):
                a=answer(self.c,x,-3,right if self.c["fold"] else 0,ref_last)
                b=value(rows,x,-3,left if self.c["fold"] else 0,last,self.callee)
                compare("long-state" if not self.c["fold"] else "long-fold",(seq,i),b,a)
                if self.c["fold"]:
                    if a is None or b is None:break
                    right,left=a,b
                else:
                    if a is not None:ref_last=a
                    if b is not None:last=b
            if not seq and self.c["fold"]:compare("empty-fold",[],left,right)
        result=dict(exact=not errors,test_count=count,errors=errors,first=first)
        self.cache[key]=result;return result
