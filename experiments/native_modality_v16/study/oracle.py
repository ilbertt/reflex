"""Private-to-verifier targets. No part of this module is a model input."""
import ctypes as C
import json
from pathlib import Path
from random import Random

GOALS = json.loads(Path(__file__).with_name('goals.json').read_text())
# Numeric R16 rows. The oracles are independent of learned assembly and never
# used to patch a model answer. Register 0 is the mutable input handle.
PROGRAMS = {
    'credits': [
        [2,1,0,0],[5,2,1,0],[9,5,3,1],[15,5,10,0],[18,6,0,3],
        [9,7,8,6],[15,7,8,0],[6,4,4,6],[6,3,3,2],[14,2,0,0],[13,4,0,0]],
    'frost': [
        [2,1,0,0],[5,2,1,0],[9,5,3,1],[15,5,9,0],[18,6,0,3],
        [9,7,6,8],[6,4,4,7],[6,3,3,2],[14,2,0,0],[13,4,0,0]],
    'energy': [
        [2,1,0,0],[5,2,1,0],[9,5,3,1],[15,5,9,0],[18,6,0,3],
        [12,7,10,6],[6,4,4,7],[6,3,3,2],[14,2,0,0],[13,4,0,0],
        [8,1,0,0],[13,1,0,0]],
    'floor': [
        [2,1,0,0],[5,2,1,0],[15,1,12,0],[18,4,0,3],
        [9,5,3,1],[15,5,12,0],[18,6,0,3],[9,7,6,4],
        [15,7,10,0],[11,4,6,0],[6,3,3,2],[14,4,0,0],[13,4,0,0]],
    'inversions': [
        [2,1,0,0],[5,2,1,0],[9,5,3,1],[15,5,15,0],
        [18,6,0,3],[6,7,3,2],[9,5,7,1],[15,5,13,0],
        [18,8,0,7],[9,9,8,6],[6,4,4,9],[6,7,7,2],
        [14,6,0,0],[6,3,3,2],[14,2,0,0],[13,4,0,0]],
    'lines': [
        [2,1,0,0],[5,2,1,0],[16,8,1,2],[5,9,10,0],
        [9,5,3,1],[15,5,13,0],[18,6,0,3],[19,8,3,6],
        [18,6,8,3],[10,7,6,9],[6,4,4,7],[6,3,3,2],
        [14,4,0,0],[17,8,0,0],[13,4,0,0]],
    'upper_middle': [
        # Copy into an allocated collection without changing the user buffer.
        [2,1,0,0],[15,1,27,0],[5,2,1,0],[16,4,1,1],
        [9,5,3,1],[15,5,10,0],[18,6,0,3],[19,4,3,6],
        [6,3,3,2],[14,4,0,0],
        # Adjacent insertion. i=1..n-1, j=i..1.
        [11,3,2,0],[9,5,3,1],[15,5,28,0],[11,7,3,0],
        [15,7,25,0],[7,8,7,2],[18,6,4,8],[18,9,4,7],
        [9,5,9,6],[15,5,25,0],[19,4,8,9],[19,4,7,6],
        [11,7,8,0],[14,14,0,0],[14,25,0,0],
        [6,3,3,2],[14,11,0,0],[13,3,0,0],
        [5,10,2,0],[20,10,1,10],[18,9,4,10],[17,4,0,0],[13,9,0,0]],
    'wallet': [
        [2,1,0,0],[5,2,1,0],[3,4,0,0],[9,5,3,1],[15,5,9,0],
        [18,6,0,3],[6,4,4,6],[6,3,3,2],[14,3,0,0],
        [4,4,0,0],[13,4,0,0]]
}

def reference(goal,xs,state):
    if goal == 'wallet':
        new = state + sum(xs)
        return new,new
    if goal == 'credits': out=sum(x for x in xs if x>0)
    elif goal == 'frost': out=len([x for x in xs if x<0])
    elif goal == 'energy': out=sum(x*x for x in xs)
    elif goal == 'floor': out=min(xs,default=0)
    elif goal == 'inversions': out=sum(x>y for i,x in enumerate(xs) for y in xs[i+1:])
    elif goal == 'lines': out=bytes(xs).count(b'\n')
    elif goal == 'upper_middle': out=sorted(xs)[len(xs)//2] if xs else 0
    else: raise KeyError(goal)
    return out,state

def cases(goal):
    """Eight directed and 56 seeded cases per goal, never sent to either model."""
    rng=Random(16277)
    byte=goal=='lines'
    directed=[[],[0],[10],[13,10],[0,255,10],[10,10,10,13],list(range(64)),[10]*64] if byte else [
        [],[0],[-13],[3,7],[5,-1,5],[-5,0,2,2,9,-2],list(range(63,-1,-1)),[4]*64]
    for i in range(64):
        if i<len(directed): xs=directed[i]
        else:
            xs=[rng.choice([10,13,rng.randrange(256)]) if byte else rng.randint(-60,60)
                for _ in range(rng.randint(0,64))]
        yield xs,rng.randint(-2500,2500)

class Program(C.Structure):
    _fields_=[('n',C.c_int),('rows',(C.c_int*4)*96)]

def machine(library):
    run=C.CDLL(str(Path(library).resolve())).r16_run
    ptr=C.POINTER(C.c_int)
    run.argtypes=[C.POINTER(Program),ptr,C.c_int,ptr,C.c_int,ptr,ptr]
    run.restype=C.c_int
    def execute(rows,xs,state):
        assert len(rows)<=96 and len(xs)<=64
        p=Program()
        p.n=len(rows)
        for i,row in enumerate(rows):
            assert len(row)==4 and all(type(x) is int and -(1<<31)<=x<(1<<31) for x in row)
            p.rows[i][:]=row
        a=(C.c_int*64)(*xs)
        s,y,used=C.c_int(state),C.c_int(),C.c_int()
        rc=run(C.byref(p),a,len(xs),C.byref(s),50000,C.byref(y),C.byref(used))
        return rc,y.value,s.value,list(a[:len(xs)]),used.value
    return execute

def verify(library):
    execute=machine(library)
    assert set(PROGRAMS)=={g['id'] for g in GOALS}
    totals={}
    for goal,rows in PROGRAMS.items():
        usage=[]
        for xs,state in cases(goal):
            rc,y,s,after,fuel=execute(rows,xs,state)
            assert not rc and (y,s)==reference(goal,xs,state) and after==xs,(goal,xs,state,rc,y,s)
            usage.append(fuel)
        assert len(usage)==64
        totals[goal]=dict(cases=len(usage),max_steps=max(usage),rows=len(rows))
    return totals

if __name__=='__main__':
    import sys
    print(json.dumps(verify(sys.argv[1]),sort_keys=True,indent=2))
