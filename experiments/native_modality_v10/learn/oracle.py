"""Independent integer semantics and test vectors for emitted workspace SSA."""
import hashlib
import random
from .corpus import X,Y,ACC,LAST,IMM,ADD,SUB,MUL,LT,EQ,SELECT,CALL

MIN=-2147483648
MAX=2147483647


def typed(rows,callee=None):
    if rows is None or len(rows)>16:return False
    if not rows:return True
    types=[]
    for op,a,b,c in rows:
        if op in (X,Y,ACC,LAST,IMM):
            if (op!=IMM and a!=0) or not MIN<=a<=MAX or b or c:return False
            t=0
        elif op==CALL:
            if a!=0 or not callee or not 0<=b<len(types) or not 0<=c<len(types) or types[b] or types[c]:return False
            t=0
        elif op in (ADD,SUB,MUL,LT,EQ,SELECT):
            if not (0<=a<len(types) and 0<=b<len(types)):return False
            if op==SELECT:
                if not 0<=c<len(types) or types[a]!=1 or types[b]!=types[c]:return False
            elif types[a] or types[b] or c:return False
            t=types[b] if op==SELECT else int(op in (LT,EQ))
        else:return False
        types.append(t)
    return types[-1]==0


def value(rows,x,y,acc,last,callee=None):
    """None is a checked overflow; a failed invocation cannot modify retained state."""
    v=[]
    for op,a,b,c in rows:
        if op in (X,Y,ACC,LAST):q=(x,y,acc,last)[op-1]
        elif op==IMM:q=a
        elif op==ADD:q=v[a]+v[b]
        elif op==SUB:q=v[a]-v[b]
        elif op==MUL:q=v[a]*v[b]
        elif op==LT:q=int(v[a]<v[b])
        elif op==EQ:q=int(v[a]==v[b])
        elif op==SELECT:q=v[b] if v[a] else v[c]
        elif op==CALL:q=value(callee,v[b],v[c],0,0)
        if q is None or q<MIN or q>MAX:return None
        v.append(q)
    return v[-1]


def sampled(row):
    seed=int.from_bytes(hashlib.sha256(row["id"].encode()).digest()[:8],"big")
    rng=random.Random(seed)
    numbers=[-3,-1,0,1,3,7,MAX,MIN]
    for node in row["rows"]:
        if node[0]==IMM:numbers += [max(MIN,min(MAX,node[1]+offset)) for offset in (-1,0,1)]
    points=[(n,m,7,-5) for i,n in enumerate(numbers) for m in (numbers[(i+1)%len(numbers)],n)]
    points += [(rng.randint(-80,80),rng.randint(-80,80),rng.randint(-60,60),rng.randint(-100,100)) for _ in range(32)]
    return points


def evaluate(pred,row):
    prior=row.get("prior_slot0")
    gold=row["rows"]
    valid=typed(pred,prior);good=bool(valid)
    if not gold or not pred:
        exact=valid and bool(not gold and pred==[])
        return dict(valid=valid,exact=exact,probes=0,first_error=None)
    if not valid:return dict(valid=False,exact=False,probes=0,first_error=None)
    checks=0;first=None
    for inputs in sampled(row):
        lhs=value(pred,*inputs,prior);rhs=value(gold,*inputs,prior)
        checks+=1
        if lhs!=rhs:
            good=False
            if first is None:first=dict(inputs=inputs,expected=rhs,got=lhs)
    if row.get("fold"):
        for collection in ([1,2,-3,4],[],[-8,10,3],[7,7,7,0,1],[-3,2147483647,3]):
            def fold(program):
                acc=0
                for x in collection:
                    acc=value(program,x,0,acc,-5,prior)
                    if acc is None:break
                return acc
            lhs,rhs=fold(pred),fold(gold)
            checks+=1
            if lhs!=rhs:
                good=False
                if first is None:first=dict(collection=collection,expected=rhs,got=lhs)
    return dict(valid=valid,exact=good,probes=checks,first_error=first)
