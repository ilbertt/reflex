"""R3 typed operations, R4 numerical stacks, G18 and R16. No language model."""
import ast
from reflex.graph import lower
from ..native_modality_v21.generator_compiler import Compiler, require
from .ladder import decode

NAMES = ('stop state length a b c i j load abs + - * < == > != not and or '
         'set_a set_b set_c if end for_i for_j break return').split()
NAMES += ['reserved29','reserved30','reserved31'] + list(map(str,range(16)))
ALLOWED = tuple(range(1,29)) + tuple(range(32,48))


class Checked(Compiler):
    def predicate(self, node):
        if isinstance(node, ast.Compare):
            return super().predicate(node)
        return self.expr(node),False

    def expr(self,n):
        if isinstance(n,ast.Constant):
            require(type(n.value) is int and 0 <= n.value <= 15)
            return self.value(5,n.value)
        if isinstance(n,ast.Compare):
            x,invert = self.predicate(n)
            return self.value(10,x,self.value(5,0)) if invert else x
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.Not):
            return self.value(10,self.expr(n.operand),self.value(5,0))
        if isinstance(n,ast.BoolOp):
            # Eager on boolean producers only (no short circuit).
            require(len(n.values)==2 and all(isinstance(z,(ast.Compare,ast.BoolOp,ast.UnaryOp))
                                              for z in n.values))
            a,b=map(self.expr,n.values)
            if isinstance(n.op,ast.And):
                return self.value(8,a,b)
            require(isinstance(n.op,ast.Or))
            return self.value(9,self.value(5,0),self.value(6,a,b))
        return super().expr(n)

    def build(self,tree):
        fn=tree.body[0]
        self.emit(22,0,1)
        self.start(self.label(('xs',)))
        for n in fn.body[:-1]:
            if isinstance(n,ast.If):
                self.condition(n,None)
            elif isinstance(n,ast.For):
                self.loop(n,None)
            else:
                self.assign(n,True)
        require(isinstance(fn.body[-1],ast.Return))
        self.finish(fn.body[-1])
        for kind,index in self.helpers.items():
            require(kind=='abs')
            self.labels=0
            self.emit(22,index,0)
            self.start(self.label(('t',)))
            same=self.label(('t',))
            neg=self.label(('t',))
            self.branch(self.value(9,0,self.value(5,0)),same,neg)
            self.start(same)
            self.emit(13,0)
            self.start(neg)
            self.emit(13,self.value(7,self.value(5,0),0))
        lower(self.rows)
        return self.rows


def graph(tape):
    """Only numeric input. decode constructs bounded nodes, never parses text."""
    if not (type(tape) is list and 0<len(tape)<=96 and
            all(type(t) is int and t in ALLOWED for t in tape)):
        raise ValueError('action vocabulary')
    return Checked(False).build(decode(tape))


def typed(tape):
    """R3. Explicit producer links, lexical locals and nesting depth."""
    graph(tape)
    stack,env,frames,out=[],{},{},[]
    depth=0
    for pos,t in enumerate(tape):
        count=2 if t in (*range(10,17),18,19,28) else 1 if t in (8,9,17,20,21,22,23,25,26) else 0
        args=stack[-count:] if count else []
        if count:
            del stack[-count:]
        if 3<=t<=7:
            args=[env[t]]
        kind='pred' if 13<=t<=19 else 'i32' if t<20 or t>=32 else 'control' if t>=23 else 'bind'
        if t==24:
            depth-=1
            env,opening=frames.pop(depth)
            args=[opening]
        if t in (23,25,26):
            frames[depth]=env.copy(),pos
            depth+=1
            if t!=23:
                env[t-19]=pos
        if t in (20,21,22):
            env[t-17]=pos
        if kind in ('i32','pred'):
            stack.append(pos)
        out.append([NAMES[t],kind,depth,args])
    return out


def untyped(rows):
    tape=[NAMES.index(row[0]) for row in rows]
    if typed(tape)!=rows:
        raise ValueError('scoped dependency')
    return tape
