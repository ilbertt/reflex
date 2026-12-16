"""Small closed language for the separately fitted resident student."""
import itertools
import json
from pathlib import Path
import random

from ...native_modality_v21.guest.live import EXTRA

PANEL=Path(__file__).with_name('panel.json')
SETUP=dict(id='setup',request='return length and keep state',tape=[2,1,28])
VISIBLE=[([2,-3,4,0],5),([],-2),([3,6,0,-1],1)]


def execute(tape,xs,s):
    stack=[]
    for op in tape[:-1]:
        if op==1:
            v=s
        elif op==2:
            v=len(xs)
        elif 32<=op<=47:
            v=op-32
        else:
            b=stack.pop()
            a=stack.pop()
            v={10:a+b,11:a-b,12:a*b,13:int(a<b),14:int(a==b)}[op]
        if not -2147483648<=v<=2147483647:
            return None,s
        stack.append(v)
    assert len(stack)==2 and tape[-1]==28
    return tuple(stack)


def hidden():
    rng=random.Random(23666)
    states=[-2147483648,2147483647,-2147483647,2147483646,-1,0,1,5,1048576]
    for i in range(96):
        xs=[rng.randrange(-30,31) for _ in range(i%17)]
        s=states[i%9] if i<54 else rng.randrange(-1000000,1000000)
        if (xs,s) in VISIBLE+EXTRA:
            s=42
        yield xs,s


def tasks():
    rows=json.loads(PANEL.read_bytes())
    for item in rows+[SETUP.copy()]:
        for key,cases in [('public',VISIBLE),('probes',EXTRA),('hidden',hidden())]:
            item[key]=[[xs,s,*execute(item['tape'],xs,s)] for xs,s in cases]
        yield item


def signature(tape):
    return tuple(execute(tape,[0]*n,s) for n,s in itertools.product(
                 (0,1,4,8,16),(-2147483648,-6,0,1,4,2147483647)))


def bank():
    # Held-out semantic exclusions, independent of prompt, include commutative reversals.
    reserved={signature(row['tape']) for row in json.loads(PANEL.read_bytes())}
    assert len(reserved)==8
    args={1:'state',2:'length',**{32+k:str(k) for k in range(16)}}
    ops={10:'plus',11:'minus',12:'times',13:'less than',14:'equal to'}
    expr=[([k],v) for k,v in args.items()]
    for a,b in itertools.product(args,repeat=2):
        if a>=32 and b>=32:
            continue
        for op,word in ops.items():
            expr.append(([a,b,op],f'{args[a]} {word} {args[b]}'))
    for tape,phrase in expr:
        for st,suffix in [(1,'keep state'),(2,'save length')]:
            goal=tape+[st,28]
            if signature(goal) in reserved:
                continue
            for verb in ['return','compute','replace with','now return']:
                yield dict(request=f'{verb} {phrase} and {suffix}',tape=goal)
