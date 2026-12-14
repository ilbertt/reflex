"""Bounded AST interpreter for synthetic diagnostics only.

No Python code object is generated, imported or evaluated. Instead an explicit
whitelist visitor computes only bounded scalars and flat numerical collections.
The deployed guest and native controller never consume this module or its data.
"""
import argparse
import ast
import json
import operator
from pathlib import Path
import re
import time
from .oracle import GOALS, cases, reference

class Reject(Exception):
    pass

def need(test,reason='syntax'):
    if not test: raise Reject(reason)

def integer(n):
    need(type(n) in (int,bool),'type')
    need(-(1<<31)<=n<1<<31,'overflow')
    return n

def series(a):
    need(type(a) in (list,tuple,range),'type')
    need(len(a)<=128,'size')
    return a

def vector(seq):
    result=[]
    for n in seq:
        need(len(result)<128,'size')
        result.append(integer(n))
    return result

def parse(text):
    need(len(text)<=4096,'length')
    fenced=re.fullmatch(r'\s*```(?:python|py)?\s*\n(.*?)\n?\s*```\s*',text,re.I|re.S)
    code=fenced.group(1) if fenced else text
    try: tree=ast.parse(code.strip())
    except (ValueError,SyntaxError,RecursionError): raise Reject('parse')
    need(sum(1 for _ in ast.walk(tree))<=350,'size')
    need(len(tree.body)==1 and isinstance(tree.body[0],ast.FunctionDef),'contract')
    f=tree.body[0]
    need(f.name=='f' and not f.decorator_list and f.returns is None,'contract')
    a=f.args
    need([v.arg for v in a.args]==['xs','state'] and not any(v.annotation for v in a.args)
         and not (a.posonlyargs or a.kwonlyargs or a.defaults or a.vararg or a.kwarg),'contract')
    return f.body

BIN={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,
     ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod,ast.Pow:operator.pow}
CMP={ast.Lt:operator.lt,ast.LtE:operator.le,ast.Gt:operator.gt,ast.GtE:operator.ge,
     ast.Eq:operator.eq,ast.NotEq:operator.ne}
BUILTINS={'min','max','sum','sorted','len','range','abs','int','enumerate'}

class Machine:
    def __init__(self,xs,state):
        self.xs=list(xs)
        self.env={'xs':self.xs,'state':state}
        self.fuel=160000

    def charge(self):
        self.fuel-=1
        need(self.fuel>=0,'fuel')

    def assign(self,target,value):
        if isinstance(target,ast.Name):
            need(target.id not in BUILTINS,'shadow')
            self.env[target.id]=value
        elif isinstance(target,ast.Tuple):
            need(len(target.elts)==len(series(value)),'unpack')
            for n,x in zip(target.elts,value): self.assign(n,x)
        else: raise Reject('target')

    def iterate(self,node):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='enumerate':
            need(len(node.args)==1 and not node.keywords)
            return enumerate(series(self.expr(node.args[0])))
        return series(self.expr(node))

    def comprehension(self,node,i):
        self.charge()
        if i==len(node.generators):
            yield self.expr(node.elt)
            return
        loop=node.generators[i]
        need(not loop.is_async)
        for value in self.iterate(loop.iter):
            self.charge()
            self.assign(loop.target,value)
            if all(self.expr(cond) for cond in loop.ifs):
                yield from self.comprehension(node,i+1)

    def call(self,n):
        if isinstance(n.func,ast.Attribute):
            need(n.func.attr=='count' and len(n.args)==1 and not n.keywords,'method')
            return series(self.expr(n.func.value)).count(integer(self.expr(n.args[0])))
        need(isinstance(n.func,ast.Name) and n.func.id in BUILTINS,'builtin')
        name=n.func.id
        if name in ("sum","min","max") and len(n.args)==1 and isinstance(n.args[0],ast.GeneratorExp):
            node=n.args[0]
            need(not n.keywords and len(node.generators)<=3)
            parent=self.env
            self.env=parent.copy()
            try:
                items=(integer(x) for x in self.comprehension(node,0))
                return integer({"sum":sum,"min":min,"max":max}[name](items))
            finally:self.env=parent
        args=[self.expr(a) for a in n.args]
        if n.keywords:
            need(name in ('min','max') and len(n.keywords)==1 and n.keywords[0].arg=='default')
            default=integer(self.expr(n.keywords[0].value))
        if name=='range':
            need(1<=len(args)<=3)
            return series(range(*[integer(i) for i in args]))
        if name in ('min','max') and len(args)>1:
            need(not n.keywords)
            return (min if name=='min' else max)(vector(args))
        need(len(args)==1)
        x=args[0]
        if name=='abs': return integer(abs(integer(x)))
        if name=='int': return int(integer(x))
        if name=='len': return len(series(x))
        nums=vector(series(x))
        if name=='sorted': return sorted(nums)
        if name=='sum': return integer(sum(nums))
        if name in ('min','max'):
            if not nums and n.keywords: return default
            return (min if name=='min' else max)(nums)
        raise Reject('builtin')

    def binary(self,op,a,b):
        need(type(op) in BIN)
        a,b=integer(a),integer(b)
        if type(op)==ast.Pow: need(0<=b<=8,'exponent')
        return integer(BIN[type(op)](a,b))

    def expr(self,n):
        self.charge()
        if isinstance(n,ast.Constant): return integer(n.value)
        if isinstance(n,ast.Name):
            need(n.id in self.env,'unbound')
            return self.env[n.id]
        if isinstance(n,ast.Call): return self.call(n)
        if isinstance(n,ast.List): return vector(self.expr(e) for e in n.elts)
        if isinstance(n,ast.Tuple): return tuple(vector(self.expr(e) for e in n.elts))
        if isinstance(n,ast.BinOp): return self.binary(n.op,self.expr(n.left),self.expr(n.right))
        if isinstance(n,ast.UnaryOp):
            x=self.expr(n.operand)
            if isinstance(n.op,ast.Not): return not x
            if isinstance(n.op,ast.USub): return integer(-integer(x))
            if isinstance(n.op,ast.UAdd): return integer(+integer(x))
        if isinstance(n,ast.BoolOp):
            for arg in n.values:
                x=self.expr(arg)
                if bool(x)==isinstance(n.op,ast.Or): return x
            return x
        if isinstance(n,ast.Compare):
            a=integer(self.expr(n.left))
            for op,other in zip(n.ops,n.comparators):
                need(type(op) in CMP)
                b=integer(self.expr(other))
                if not CMP[type(op)](a,b): return False
                a=b
            return True
        if isinstance(n,ast.IfExp):
            return self.expr(n.body if self.expr(n.test) else n.orelse)
        if isinstance(n,ast.Subscript):
            x=series(self.expr(n.value))
            if isinstance(n.slice,ast.Slice):
                return x[slice(*(None if v is None else integer(self.expr(v))
                                 for v in (n.slice.lower,n.slice.upper,n.slice.step)))]
            return x[integer(self.expr(n.slice))]
        if isinstance(n,ast.ListComp):
            need(len(n.generators)<=3,'depth')
            parent=self.env
            self.env=parent.copy()
            try:
                gen=self.comprehension(n,0)
                return vector(gen)
            finally: self.env=parent
        raise Reject('expression')

    def block(self,body):
        for n in body:
            self.charge()
            if isinstance(n,ast.Return):
                answer=self.expr(n.value)
                need(type(answer)==tuple and len(answer)==2 and all(type(v)==int for v in answer),'contract')
                return answer
            if isinstance(n,ast.Assign):
                need(len(n.targets)==1)
                self.assign(n.targets[0],self.expr(n.value))
            elif isinstance(n,ast.AugAssign):
                need(isinstance(n.target,ast.Name))
                self.assign(n.target,self.binary(n.op,self.expr(n.target),self.expr(n.value)))
            elif isinstance(n,ast.If):
                out=self.block(n.body if self.expr(n.test) else n.orelse)
                if out is not None: return out
            elif isinstance(n,(ast.For,ast.While)):
                need(not n.orelse)
                if isinstance(n,ast.For):
                    for value in self.iterate(n.iter):
                        self.charge()
                        self.assign(n.target,value)
                        out=self.block(n.body)
                        if out is not None:return out
                else:
                    while self.expr(n.test):
                        self.charge()
                        out=self.block(n.body)
                        if out is not None:return out
            else: raise Reject('statement')
        return None

def score(record,goal):
    count=0
    start=time.perf_counter()
    try:
        if record['redacted']:raise Reject('redacted')
        body=parse(record['text'])
        for xs,state in cases(goal):
            machine=Machine(xs,state)
            answer=machine.block(body)
            need(answer is not None,'return')
            if answer!=reference(goal,xs,state) or machine.xs!=xs:
                result='wrong'
                break
            count+=1
        else: result='correct'
    except Reject as e:result='unsupported:'+str(e)
    except (ArithmeticError,IndexError,ValueError,TypeError,RecursionError): result='runtime_error'
    return dict(goal=goal,status=result,passed=count,judge_ms=1000*(time.perf_counter()-start))

def evaluate(directory):
    data=json.loads((directory/'generations.json').read_text())
    assert len(data)==2*len(GOALS)
    rows=[]
    for i,rec in enumerate(data):
        goal=GOALS[i//2]
        assert rec['prompt']==goal['prompts'][i%2]
        rows.append(dict(wording=i%2,**score(rec,goal['id'])))
    return dict(rows=rows,correct=sum(r['status']=='correct' for r in rows),
                wrong=sum(r['status']=='wrong' for r in rows),
                runtime_errors=sum(r['status']=='runtime_error' for r in rows),
                unsupported=sum(r['status'].startswith('unsupported:') for r in rows))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    args=p.parse_args()
    print(json.dumps(evaluate(args.directory),sort_keys=True,indent=2))
