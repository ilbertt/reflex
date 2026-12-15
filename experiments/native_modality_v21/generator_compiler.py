"""Offline compiler for generated, pure-input, checked-i32 training programs.

Nothing in this module is part of neural decoding or the guest. Source syntax
is traversed as data. Never execute, evaluate or import a generated program.
"""
import ast

from reflex.graph import lower


class Unsupported(ValueError):
    """Outside the training subset, including exceeding a graph capacity."""


def require(ok):
    if not ok:
        raise Unsupported("outside generated subset")


OPS = {ast.Add: 6, ast.Sub: 7, ast.Mult: 8}
ARGUMENTS = ('xs', 's')
LOCALS = ('a', 'b', 'c')


class Compiler:
    def __init__(self, outline):
        self.rows = []
        self.helpers = {}
        self.labels = 0
        self.outline = outline

    def emit(self, *fields):
        if len(self.rows) == 96:
            raise Unsupported("graph limit")
        self.rows.append([*fields, *([0] * (6 - len(fields)))])

    def result(self, op, *args):
        k = self.next
        require(k < 15)
        self.emit(op, k, *args)
        self.next += 1
        return k

    def value(self, op, *args):
        # All computations up to the terminal state store are pure.
        key = (op, *args)
        if key not in self.cache:
            self.cache[key] = self.result(op, *args)
        return self.cache[key]

    def label(self, names):
        label = self.labels
        require(label < 32)
        self.labels += 1
        return label, tuple(names)

    def start(self, target):
        label, names = target
        self.emit(23, label)
        self.next = 0
        self.cache = {}
        self.env = {}
        for name in names:
            if name == 'xs':
                self.cache[(1,)] = self.result(24, 1)
            else:
                self.env[name] = self.result(24, 0)

    def edge(self, side, target):
        for name in target[1]:
            self.emit(25, side, self.env[name])

    def jump(self, target):
        self.edge(0, target)
        self.emit(14, target[0])

    def branch(self, pred, zero, nonzero):
        self.edge(0, zero)
        self.edge(1, nonzero)
        self.emit(15, pred, zero[0], nonzero[0])

    def call(self, kind, x):
        fn = self.helpers.setdefault(kind, len(self.helpers)+1)
        return self.value(12, fn, x)

    def expr(self, n):
        if isinstance(n, ast.Name):
            if n.id == 's':
                return self.value(3)
            require(n.id in self.env)
            return self.env[n.id]
        if isinstance(n, ast.Constant):
            require(type(n.value) is int and 0 <= n.value <= 8)
            return self.value(5, n.value)
        if isinstance(n, ast.Subscript):
            require(isinstance(n.value, ast.Name) and n.value.id == 'xs')
            return self.value(18, self.value(1), self.expr(n.slice))
        if isinstance(n, ast.BinOp):
            require(type(n.op) in OPS)
            x, y = self.expr(n.left), self.expr(n.right)
            if self.outline and x == y and isinstance(n.op, ast.Mult):
                return self.call('square', x)
            return self.value(OPS[type(n.op)], x, y)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            require(len(n.args) == 1 and not n.keywords)
            if n.func.id == 'len':
                require(isinstance(n.args[0], ast.Name) and n.args[0].id == 'xs')
                return self.value(2, self.value(1))
            if n.func.id == 'abs':
                return self.call('abs', self.expr(n.args[0]))
        raise Unsupported("expression")

    def predicate(self, n):
        require(isinstance(n, ast.Compare) and len(n.ops) == len(n.comparators) == 1)
        op = type(n.ops[0])
        x, y = self.expr(n.left), self.expr(n.comparators[0])
        if op is ast.Gt:
            return self.value(9, y, x), False
        require(op in (ast.Lt, ast.Eq, ast.NotEq))
        return self.value(9 if op is ast.Lt else 10, x, y), op is ast.NotEq

    def assign(self, n, create):
        require(isinstance(n, (ast.Assign, ast.AugAssign)))
        if isinstance(n, ast.Assign):
            require(len(n.targets) == 1)
            target = n.targets[0]
        else:
            target = n.target
        require(isinstance(target, ast.Name) and target.id in LOCALS)
        name = target.id
        require(create or name in self.env)
        x = self.expr(n.value)
        if isinstance(n, ast.AugAssign):
            require(type(n.op) in OPS and name in self.env)
            x = self.value(OPS[type(n.op)], self.env[name], x)
        self.env[name] = x

    def finish(self, n):
        require(isinstance(n.value, ast.Tuple) and len(n.value.elts) == 2)
        result, state = n.value.elts
        x = self.expr(result)
        if not (isinstance(state, ast.Name) and state.id == 's'):
            self.emit(4, self.expr(state))
        self.emit(13, x)

    def condition(self, n, end):
        require(not n.orelse and n.body)
        test, invert = self.predicate(n.test)
        after = self.label(self.env)
        first = n.body[0]
        if isinstance(first, ast.Break):
            require(end is not None and len(n.body) == 1)
            yes = end
        else:
            yes = self.label(self.env)
        self.branch(test, yes if invert else after, after if invert else yes)
        if yes != end:
            self.start(yes)
            if isinstance(first, ast.Return):
                require(len(n.body) == 1)
                self.finish(first)
            else:
                for statement in n.body:
                    self.assign(statement, False)
                self.jump(after)
        self.start(after)

    def loop(self, n, outer):
        # The only dynamic bounds are the immutable input length and a
        # surrounding loop index, so recomputation cannot alter trip counts.
        require(not n.orelse and isinstance(n.target, ast.Name))
        index = n.target.id
        require(index in ('i','j') and index not in self.env)
        source = n.iter
        require(isinstance(source, ast.Call) and isinstance(source.func, ast.Name)
                and source.func.id == 'range' and len(source.args) == 1 and not source.keywords)
        limit = source.args[0]
        require((isinstance(limit, ast.Call) and isinstance(limit.func, ast.Name)
                 and limit.func.id == 'len') or
                (isinstance(limit, ast.Name) and limit.id == outer))
        saved = tuple(self.env)
        self.env[index] = self.value(5, 0)
        header = self.label(self.env)
        body = self.label(self.env)
        done = self.label(saved)
        self.jump(header)
        self.start(header)
        test = self.value(9, self.env[index], self.expr(limit))
        self.branch(test, done, body)
        self.start(body)
        for statement in n.body:
            if isinstance(statement, ast.If):
                self.condition(statement, done)
            elif isinstance(statement, ast.For):
                require(outer is None)
                self.loop(statement, index)
            else:
                self.assign(statement, False)
        self.env[index] = self.value(6, self.env[index], self.value(5, 1))
        self.jump(header)
        self.start(done)

    def compile(self, source):
        tree = ast.parse(source)
        require(len(tree.body)==1 and isinstance(tree.body[0], ast.FunctionDef))
        fn = tree.body[0]
        args = fn.args
        require(fn.name=='solve' and not fn.decorator_list and not fn.returns
                and tuple(a.arg for a in args.args)==ARGUMENTS
                and all(not a.annotation for a in args.args)
                and not (args.posonlyargs or args.kwonlyargs or args.defaults
                         or args.vararg or args.kwarg))
        self.emit(22, 0, 1)
        self.start(self.label(('xs',)))
        for n in fn.body[:-1]:
            if isinstance(n, ast.If):
                self.condition(n, None)
            elif isinstance(n, ast.For):
                self.loop(n, None)
            else:
                self.assign(n, True)
        require(isinstance(fn.body[-1], ast.Return))
        self.finish(fn.body[-1])
        for kind, index in self.helpers.items():
            self.labels = 0
            self.emit(22, index, 0)
            self.start(self.label(('t',)))
            if kind == 'square':
                self.emit(13, self.value(8, 0, 0))
            else:
                same = self.label(('t',))
                neg = self.label(('t',))
                test = self.value(9, 0, self.value(5, 0))
                self.branch(test, same, neg)
                self.start(same)
                self.emit(13, 0)
                self.start(neg)
                self.emit(13, self.value(7, self.value(5, 0), 0))
        lower(self.rows)
        return self.rows


def compile_source(source, outline=False):
    """Compile a training program, optionally lifting squares into scalar calls."""
    return Compiler(outline).compile(source)
