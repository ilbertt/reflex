"""Deterministic laboratory. Run on Boat. No models or evaluation-time synthesis."""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile

from reflex.graph import lower
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v19.judge import read,save
from ..native_modality_v20.text_judge import body
from .source import run
from ..native_modality_v21.judge import _expect
from ..native_modality_v22.data import contract
from ..native_modality_v22.representation import encode as pack, decode as unpack
from ..native_modality_v22.seal import panels,PUBLIC
from .ladder import encode,normalize,prefix,unprefix
from .machine import graph,typed,untyped
from .oracle import execute,signature,fingerprint,audit

ROOT=Path(__file__).parent
LO,HI=-2**31,2**31-1


def cases():
    cases=list(PUBLIC)
    for s in (0,-1,1,LO,HI):
        for x in ([],[0],[1],[-1],[1,-1],[LO,HI],[HI,1,-1],[LO,-1],[-46341,46341]):
            if (x,s) not in cases:
                cases.append((x,s))
    rng=random.Random(236)
    while len(cases)<102:
        x=[rng.randint(-16,16) for _ in range(rng.randint(1,16))]
        cases.append((x,rng.choice(x+[rng.randint(-16,16)])))
    assert len({str(t) for t in cases})==102
    return cases


def program(lines):
    return 'def solve(xs, s):\n'+''.join('    '+s+'\n' for s in lines)


def propose(r,l,split):
    """Fixed structural holdouts, with some in-family tests for local contrasts."""
    pick=r.choice
    new=split=='test'
    k=str(r.randint(0,9) if not new else pick([10,11,12]) if r.randrange(2) else r.randint(0,9))
    x=pick(['len(xs)','s'])
    y='s' if x!='s' else 'len(xs)'
    op=pick(['+','-','*'])
    other=pick(['+','-','*'])
    cmp=pick(['<','==','>','!='])
    p=pick([x,y,k])
    term=pick(['i','xs[i]'])
    lines=[]
    state='s'
    if l==0:
        value=pick(['s','len(xs)',k])
    if l==1:
        left,right=pick([(x,k),(k,x),(x,y)])
        value=f'{left} {pick([op,op,cmp])} {right}'
    if l==2:
        value=f'({x} {op} {k}) {other} {p}'
        if new and r.randrange(2):
            value=f'{y} - ({value})'
    if l==3:
        lines=[f'a = {x} {op} {k}',f'if a {cmp} {y}:',f'    return {p}, s']
        value=f'a {other} {p}'
    if l==4:
        cond=f'{x} {cmp} {k}'
        if new or r.randrange(3)==0:
            cond=f'({cond}) {pick(["and","or"])} ({y} < {p})'
        lines=[f'a = {y}',f'if {cond}:',f'    a = {x} {op} {p}']
        if new:
            lines.extend([f'if a == {k}:',f'    return {y}, s'])
        value=f'a {other} {k}'
    if l==5:
        lines=[f'a = {p}','for i in range(len(xs)):']
        if new:
            lines.extend([f'    if xs[i] {cmp} {k}:','        break'])
        lines.append(f'    a = a {op} ({term} {other} {k})')
        value='a'
    if l==6:
        lines=[f'a = abs({x} {op} {k})',f'b = {y} {other} a',f'if b {cmp} {p}:',
               '    return b, s' if new else f'    b = b + {p}']
        value='abs(b - a)' if new else 'b - a'
    if l==7:
        lines=[f'a = {p}','for i in range(len(xs)):']
        if new:
            lines.extend(['    for j in range(i):',f'        a = a {op} ({term} {other} xs[j])'])
        else:
            lines.extend([f'    a = a {op} {term}','for i in range(len(xs)):',f'    a = a {other} (xs[i] - {k})'])
        value=state='a'
    return program(lines+[f'return {value}, {state}'])


def describe(source):
    """Controlled wording from syntax. Fresh language comes from a different author."""
    def expr(n):
        if isinstance(n,ast.Name):
            return {'s':'original state','i':'position','j':'earlier position'}.get(n.id,n.id)
        if isinstance(n,ast.Constant):
            return str(n.value)
        if isinstance(n,ast.Call):
            return 'list length' if n.func.id=='len' else 'magnitude of ('+expr(n.args[0])+')'
        if isinstance(n,ast.Subscript):
            return 'reading at '+expr(n.slice)
        if isinstance(n,ast.UnaryOp):
            return "not ("+expr(n.operand)+")"
        if isinstance(n,ast.BoolOp):
            return (' and ' if isinstance(n.op,ast.And) else ' or ').join(map(expr,n.values))
        ops={ast.Add:'plus',ast.Sub:'minus',ast.Mult:'times',ast.Eq:'equals',
             ast.NotEq:'differs from',ast.Lt:'is below',ast.Gt:'exceeds'}
        op,r=(n.ops[0],n.comparators[0]) if isinstance(n,ast.Compare) else (n.op,n.right)
        return '('+expr(n.left)+' '+ops[type(op)]+' '+expr(r)+')'
    def render(nodes):
        parts=[]
        for n in nodes:
            if isinstance(n,ast.Return):
                a,b=n.value.elts
                t='Report '+expr(a)+' and '+('preserve state' if expr(b)=='original state' else 'save '+expr(b))
            elif isinstance(n,ast.If):
                t='If '+expr(n.test)+', do ['+render(n.body)+']'
            elif isinstance(n,ast.For):
                t='For each '+('zero-based position' if n.target.id=='i' else 'earlier position')+' in order ['+render(n.body)+']'
            elif isinstance(n,ast.Break):
                t='Exit this scan'
            else:
                t='Set '+expr(n.targets[0])+' to '+expr(n.value)
            parts.append(t+'.')
        return ' '.join(parts)
    return render(ast.parse(source).body[0].body)


def shape(tape):
    return tuple(32 if t>=32 else t for t in tape)


def verify(vm,r,bank):
    source=r['source']
    tape=encode(source)
    norm=normalize(source)
    pre=prefix(tape)
    ops=typed(tape)
    rows=graph(tape)
    code=lower(rows)
    assert tape==encode(norm)==unprefix(pre)==untyped(ops)
    assert lower(unpack(pack(rows,'R2'),'R2'))==code
    texts=[body(s) for s in (source,norm)]
    checks=[]
    for xs,s in bank:
        expected=execute(tape,xs,s)
        case=[xs,s,*(expected if expected is not None else (None,s))]
        assert all(_expect(run(z,xs,s)+(0,),case)[0] for z in texts),(r,case)
        assert _expect(vm(code,xs,s),case)[0],(r,case,vm(code,xs,s))
        checks.append(case)
    r.update(tape=tape,normal=norm,prefix=pre,ops=ops,actions=rows,spec=contract(vm,rows),
             prompt=r.get('prompt') or describe(norm),public=checks[:6],hidden=checks[6:],
             words=[r.get('prompt') or describe(norm)])
    return r


def keys(tape):
    return tuple(map(str,(ast.dump(ast.parse(normalize_from(tape))),fingerprint(tape),signature(tape),graph(tape))))


def normalize_from(tape):
    from .ladder import decode
    return ast.unparse(ast.fix_missing_locations(decode(tape)))


def build(vm,folder,probe=False):
    rng=random.Random(2301)
    seen=[set() for _ in range(4)]
    bank=cases()
    splits={}
    def add(tape):
        k=keys(tape)
        if any(x in s for s,x in zip(seen,k)):
            return False
        for s,x in zip(seen,k):
            s.add(x)
        return True
    # Reserve fresh behavior before generating any training record.
    fresh=read(ROOT/'fresh.json')
    assert len(fresh)==24
    for r in fresh:
        assert add(encode(r['source'])),r['id']
        verify(vm,r,bank)
    splits['fresh']=fresh
    # Reserve the finite L0 domain before higher levels can consume it.
    simple={"test":[42,43,44],"dev":[41],"train":[1,2,32,33,34,35,36,37]}
    for tokens in simple.values():
        for t in tokens:
            assert add([t,1,28])
    for split,sizes in [('test',[3]+[16]*7),('dev',[1]+[4]*7),
                        ('train',[8,64,200,170,170,150,150,128])]:
        rows=[]
        for l,count in enumerate(sizes):
            count=2 if probe and l else count
            for n in range(count):
                for _ in range(3000):
                    if l==0:
                        src=normalize_from([simple[split][n],1,28])+"\n"
                        break
                    src=propose(rng,l,split)
                    tape=encode(src)
                    if split=='test' and l==0 and tape[0] not in (42,43,44):
                        continue
                    if add(tape):
                        break
                else:
                    raise RuntimeError((split,l,n))
                rec=dict(id=f'{split}-{l}-{n:03}',level=l,source=src)
                rows.append(verify(vm,rec,bank if split!='train' else bank[:22]+bank[33:43]))
            print(split,l,count,flush=True)
        if split=='train':
            rng.shuffle(rows)
        splits[split]=rows
    cross=audit(splits)
    assert not any(n for pair in cross.values() for n in pair.values()),cross
    save(folder/'overlap.json',cross)
    history=panels()[0]
    for r in history:
        r.update(prompt=r['words'][2],level=8)
    splits['history']=history
    summary={}
    for name,rows in splits.items():
        save(folder/(name+'.json'),rows)
        summary[name]=dict(count=len(rows),levels=Counter(t['level'] for t in rows),
            cases=sum(len(t['public'])+len(t['hidden']) for t in rows),
            traps=sum(c[2] is None for t in rows for c in t['public']+t['hidden']))
    save(folder/'profile.json',summary)
    print(summary)


if __name__=='__main__':
    folder=Path(sys.argv[1])
    folder.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        build(engines(Path(tmp))[0],folder,'--pilot' in sys.argv)
