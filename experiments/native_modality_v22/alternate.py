"""Expose typed mathematical relations to an independently authored verbalizer."""
import ast
import operator
from pathlib import Path
import sys
from .language import phrase
from ..native_modality_v19.judge import read,save
from ..native_modality_v21.corpus import CASES
from ..native_modality_v20.text_judge import body,run

OPS={ast.Add:'+',ast.Sub:'-',ast.Mult:'*',ast.Gt:'>',ast.Lt:'<',ast.Eq:'==',ast.NotEq:'!='}
FN={'+':operator.add,'-':operator.sub,'*':operator.mul,'<':operator.lt,
    '>':operator.gt,'==':operator.eq,'!=':operator.ne,'abs':abs}


def relation(node):
    if isinstance(node,ast.Name):
        return {'s':'scalar','i':'position','a':'total'}[node.id]
    if isinstance(node,ast.Constant):
        return node.value
    if isinstance(node,ast.Subscript) and ast.unparse(node)=='xs[i]':
        return 'entry'
    if isinstance(node,ast.BinOp):
        return [OPS[type(node.op)],relation(node.left),relation(node.right)]
    if isinstance(node,ast.Compare) and len(node.ops)==1:
        return [OPS[type(node.ops[0])],relation(node.left),relation(node.comparators[0])]
    if isinstance(node,ast.Call):
        if ast.unparse(node)=='len(xs)':
            return 'length'
        if node.func.id=='abs':
            return ['abs',relation(node.args[0])]
    raise ValueError('unsupported relation')


def extract(t):
    seq=body(t['source'])
    spec=dict(id=t['id'],kind='scalar')
    if t['family'] in ('fold','selective'):
        initial,loop,*seq=seq
        assert isinstance(loop,ast.For) and ast.unparse(loop.iter)=='range(len(xs))'
        item,=loop.body
        condition=None
        if isinstance(item,ast.If):
            assert not item.orelse
            condition=relation(item.test)
            item,=item.body
        assert isinstance(item,ast.AugAssign) and item.target.id=='a'
        spec.update(kind='reduction',initial=relation(initial.value),predicate=condition,
                    combine=OPS[type(item.op)],term=relation(item.value))
    if len(seq)==2:
        control=seq[0]
        assert isinstance(control,ast.If) and not control.orelse
        spec.update(condition=relation(control.test),alternative=relation(seq[1].value.elts[0]))
        if spec['kind']=='scalar':
            spec['kind']='piecewise'
        value,=control.body
    else:
        value,=seq
    out,state=value.value.elts
    spec.update(result=relation(out),save=ast.unparse(state)!='s')
    returns=[value,seq[1]] if len(seq)==2 else [value]
    spec['save']=any(ast.unparse(r.value.elts[1])!='s' for r in returns)
    if spec['save']:
        assert all(ast.unparse(r.value.elts[0])==ast.unparse(r.value.elts[1]) for r in returns)
    return spec


def check(spec,xs,s):
    env=dict(length=len(xs),scalar=s)
    def expr(t):
        if isinstance(t,int):
            return t
        if isinstance(t,str):
            return env[t]
        y=FN[t[0]](*(expr(a) for a in t[1:]))
        if not -2**31<=y<2**31:
            raise OverflowError
        return y
    try:
        if spec['kind']=='reduction':
            env['total']=expr(spec['initial'])
            for i,x in enumerate(xs):
                env.update(position=i,entry=x)
                if spec['predicate'] is None or expr(spec['predicate']):
                    env['total']=expr([spec['combine'],'total',spec['term']])
        answer=expr(spec['result'] if 'condition' not in spec or expr(spec['condition']) else spec['alternative'])
        return 0,answer,answer if spec['save'] else s,list(xs)
    except OverflowError:
        return 6,0,s,list(xs)


def make(train,out):
    out.mkdir()
    idx={r['id']:r for r in read(train/'records.json')}
    keys=read(train/'broad.json')[:4000]
    tally={}
    for i in keys:
        t=idx[i]
        if t['family'] not in ('scalar','conditional','fold','selective'):
            continue
        spec=extract(t)
        code=body(t['source'])
        for x,s in CASES:
            assert check(spec,x,s)==run(code,x,s),i
        # Use stable IDs solely to choose between editorial variants.
        t['words'][2:]=[phrase(spec,False),phrase(spec,True)]
        assert len(set(t['words']))==4
        tally[t['family']]=tally.get(t['family'],0)+1
    save(out/'broad.json',keys)
    save(out/'records.json',[idx[k] for k in keys])
    save(out/'dev.json',read(train/'dev.json'))
    print(tally)


if __name__=='__main__':
    make(*map(Path,sys.argv[1:]))
