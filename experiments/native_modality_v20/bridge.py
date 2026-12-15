"""Post-selection diagnostic only. Recognize a subset of safe ASTs, no execution."""
import ast
from pathlib import Path
import sys
import tempfile
from reflex.graph import lower
from reflex.regions import build
from .text_judge import body, run
from ..native_modality_v19.judge import read,save
from ..native_modality_v17.corpus.build import engines


def translate(code):
    # Reject anything outside one scalar update with optional guards and post.
    def name(node):
        if not isinstance(node,ast.Name):
            raise ValueError
        return node.id
    def assignment(n):
        if not isinstance(n,ast.Assign) or len(n.targets)!=1:
            raise ValueError
        return name(n.targets[0]),ast.unparse(n.value)
    if len(code) not in (3,4):
        raise ValueError
    initial,loop,*rest=code
    a,expr=assignment(initial)
    if a in ('xs','s') or not isinstance(loop,ast.For) or loop.orelse:
        raise ValueError
    start=['0','s','1'].index(expr)
    seq=ast.unparse(loop.iter)
    i=None
    if seq=='xs':
        x=name(loop.target)
    elif seq=='enumerate(xs)' and isinstance(loop.target,ast.Tuple):
        i,x=map(name,loop.target.elts)
    else:
        raise ValueError
    if len({a,x,i,'xs','s'})!=5:
        raise ValueError
    statements=loop.body
    stop=guard=0
    if len(statements)==2:
        cond=statements[0]
        if not (isinstance(cond,ast.If) and not cond.orelse and len(cond.body)==1
                and isinstance(cond.body[0],ast.Break)):
            raise ValueError
        stop=['',x+' == 0',x+' < 0',x+' == s'].index(ast.unparse(cond.test))
        statements=statements[1:]
    update,=statements
    if isinstance(update,ast.If):
        if update.orelse:
            raise ValueError
        guard=['',x+' > 0',x+' < 0',x+' == s',x+' != 0'].index(ast.unparse(update.test))
        update,=update.body
    if not isinstance(update,ast.AugAssign) or name(update.target)!=a:
        raise ValueError
    term=[x,'1',i,x+' * '+x,x+' - s'].index(ast.unparse(update.value))
    join=[ast.Add,ast.Sub,ast.Mult].index(type(update.op))
    ret=rest[-1]
    if not isinstance(ret,ast.Return) or not isinstance(ret.value,ast.Tuple):
        raise ValueError
    result,state=map(ast.unparse,ret.value.elts)
    if len(rest)==2:
        dest,expr=assignment(rest[0])
        if dest in ('xs','s') or result!=dest:
            raise ValueError
    else:
        expr=result
    post=[a,'abs('+a+')',a+' * '+a, 'max('+a+', s)']
    return [start,stop,guard,term,join,0,post.index(expr),['s',result].index(state)]


def verify(root,out):
    labels=read(root/'outputs/control-scores.json')['rows']
    tasks={r['id']:r for r in read(root/'preflight/sealed/private.json')}
    summary={}
    with tempfile.TemporaryDirectory() as work:
        vm=engines(Path(work))[0]
        for arm in ('stock','adapted','coder','strong'):
            accepted={}
            for r in read(root/'outputs/controls'/(arm+'.json')):
                ident=r['id']
                if labels[arm][ident]['status']!='correct':
                    continue
                code=body(r['text'][0])
                try:
                    v=translate(code)
                except ValueError:
                    continue
                rows=lower(build(v))
                cases=tasks[ident]['public']+tasks[ident]['hidden']
                for xs,s,_,_ in cases:
                    assert vm(rows,xs,s)[:4]==run(code,xs,s)
                accepted[ident]=dict(v=v,cases=len(cases),cohort=tasks[ident]['cohort'])
            summary[arm]=accepted
            print(arm,len(accepted),sum(t['cohort']=='B' for t in accepted.values()))
    save(out,summary)


if __name__=='__main__':
    verify(*map(Path,sys.argv[1:]))
