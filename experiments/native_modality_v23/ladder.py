import ast
import re
import unittest

LITS = range(32, 48)
LOCALS = ("a", "b", "c")
BIN = {ast.Add: 10, ast.Sub: 11, ast.Mult: 12}
CMP = {ast.Lt: 13, ast.Eq: 14, ast.Gt: 15, ast.NotEq: 16}
SYM = {10: "+", 11: "-", 12: "*", 13: "<", 14: "==", 15: ">", 16: "!=", 18: "and", 19: "or"}


def _need(ok, message="invalid program"):
    if not ok:
        raise ValueError(message)


def _name(name, load=True):
    return ast.Name(id=name, ctx=ast.Load() if load else ast.Store())


class _Decoder:
    def __init__(self, tape):
        self.t = tape
        self.p = 0

    def exprs(self, loops, initialized):
        stack = []
        stops = {20, 21, 22, 23, 25, 26, 28}
        while self.p < len(self.t) and self.t[self.p] not in stops:
            tok = self.t[self.p]
            self.p += 1

            def pop():
                _need(bool(stack), "missing expression operand")
                return stack.pop()

            if tok in LITS:
                item = (ast.Constant(value=tok - 32), "int", 1)
            elif tok == 1:
                item = (_name("s"), "int", 1)
            elif tok == 2:
                item = (ast.Call(func=_name("len"), args=[_name("xs")], keywords=[]), "int", 1)
            elif 3 <= tok <= 5:
                name = LOCALS[tok - 3]
                _need(name in initialized, "read of uninitialized local")
                item = (_name(name), "int", 1)
            elif tok in (6, 7):
                _need(loops >= tok - 5, "loop variable out of scope")
                item = (_name("i" if tok == 6 else "j"), "int", 1)
            elif tok in (8, 9, 17):
                value, typ, depth = pop()
                if tok == 8:
                    _need(typ == "int", "invalid xs index")
                    node = ast.Subscript(value=_name("xs"), slice=value, ctx=ast.Load())
                    typ = "int"
                elif tok == 9:
                    _need(typ == "int", "abs requires scalar")
                    node = ast.Call(func=_name("abs"), args=[value], keywords=[])
                else:
                    _need(typ == "bool", "not requires boolean")
                    node, typ = ast.UnaryOp(op=ast.Not(), operand=value), "bool"
                item = (node, typ, depth + 1)
            elif 10 <= tok <= 16 or tok in (18, 19):
                right, rt, rd = pop()
                left, lt, ld = pop()
                if tok in (18, 19):
                    _need(lt == rt == "bool", "boolean operands required")
                    node = ast.BoolOp(op=ast.And() if tok == 18 else ast.Or(), values=[left, right])
                    typ = "bool"
                else:
                    _need(lt == rt == "int", "integer operands required")
                    if tok <= 12:
                        op = {10: ast.Add, 11: ast.Sub, 12: ast.Mult}[tok]()
                        node, typ = ast.BinOp(left=left, op=op, right=right), "int"
                    else:
                        op = {13: ast.Lt, 14: ast.Eq, 15: ast.Gt, 16: ast.NotEq}[tok]()
                        node, typ = ast.Compare(left=left, ops=[op], comparators=[right]), "bool"
                item = (node, typ, max(ld, rd) + 1)
            else:
                raise ValueError("invalid expression token")
            _need(item[2] <= 96, "expression too deep")
            stack.append(item)
        _need(self.p < len(self.t), "missing statement terminator")
        return stack, self.t[self.p]

    def stmt(self, loops, initialized, mode):
        if self.p < len(self.t) and self.t[self.p] == 27:
            self.p += 1
            _need(loops > 0 and mode != "top", "break outside loop")
            return ast.Break()
        values, tok = self.exprs(loops, initialized)
        self.p += 1
        if tok in (20, 21, 22):
            _need(len(values) == 1 and values[0][1] == "int", "invalid assignment")
            name = LOCALS[tok - 20]
            if name not in initialized:
                _need(mode == "top" and name == LOCALS[len(initialized)], "locals must initialize sequentially")
                initialized.add(name)
            return ast.Assign(targets=[_name(name, False)], value=values[0][0])
        if tok == 23:
            _need(len(values) == 1 and values[0][1] == "bool", "IF requires boolean predicate")
            body = self.block(loops, initialized, "if")
            return ast.If(test=values[0][0], body=body, orelse=[])
        if tok in (25, 26):
            _need(len(values) == 1, "invalid FOR bound")
            _need(loops == tok - 25 and loops < 2, "invalid loop nesting")
            bound = values[0][0]
            is_len = isinstance(bound, ast.Call) and isinstance(bound.func, ast.Name) and bound.func.id == "len"
            _need(is_len or (tok == 26 and isinstance(bound, ast.Name) and bound.id == "i"), "invalid range bound")
            var = "i" if tok == 25 else "j"
            body = self.block(loops + 1, initialized, "for")
            return ast.For(target=_name(var, False), iter=ast.Call(func=_name("range"), args=[bound], keywords=[]), body=body, orelse=[])
        _need(tok == 28 and len(values) == 2, "malformed statement")
        _need(mode in ("top", "if"), "return must be top-level or a single IF early return")
        _need(values[1][1] == "int", "return values must be scalar")
        return ast.Return(value=ast.Tuple(elts=[values[0][0], values[1][0]], ctx=ast.Load()))

    def block(self, loops, initialized, mode):
        body = []
        while self.p < len(self.t) and self.t[self.p] != 24:
            st = self.stmt(loops, initialized, mode)
            body.append(st)
            if isinstance(st, (ast.Break, ast.Return)):
                _need(self.p < len(self.t) and self.t[self.p] == 24, "dead code")
        _need(self.p < len(self.t) and bool(body), "unclosed or empty block")
        self.p += 1
        if mode == "if" and not (len(body) == 1 and isinstance(body[0], (ast.Break, ast.Return))):
            _need(all(isinstance(st, ast.Assign) for st in body), "unsupported IF body")
        return body


def decode(tape):
    _need(type(tape) is list and 0 < len(tape) <= 96, "tape must be a nonempty list of at most 96 integers")
    _need(all(type(x) is int and x != 0 for x in tape), "invalid tape integer")
    dec = _Decoder(tape)
    initialized = set()
    body = []
    while dec.p < len(tape):
        st = dec.stmt(0, initialized, "top")
        body.append(st)
        if isinstance(st, ast.Return):
            _need(dec.p == len(tape), "dead code after return")
            break
    _need(bool(body) and isinstance(body[-1], ast.Return), "program must end with RETURN")
    fn = ast.FunctionDef(name="solve", args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="xs"), ast.arg(arg="s")], vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[]), body=body, decorator_list=[])
    return ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))


class _Encoder:
    def __init__(self, xs, s):
        self.xs, self.s = xs, s
        self.vars = {}
        self.initialized = set()
        self.loops = []

    def expr(self, node):
        if isinstance(node, ast.Constant):
            _need(type(node.value) is int and 0 <= node.value <= 15, "literal outside 0..15")
            return [32 + node.value], "int"
        if isinstance(node, ast.Name):
            if node.id == self.s:
                return [1], "int"
            if node.id in self.loops:
                return [6 + self.loops.index(node.id)], "int"
            _need(node.id in self.initialized, "unknown or uninitialized name")
            return [3 + LOCALS.index(self.vars[node.id])], "int"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            if node.func.id == "len" and len(node.args) == 1 and isinstance(node.args[0], ast.Name) and node.args[0].id == self.xs:
                return [2], "int"
            _need(node.func.id == "abs" and len(node.args) == 1, "unsupported call")
            code, typ = self.expr(node.args[0])
            _need(typ == "int", "abs requires scalar")
            return code + [9], "int"
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == self.xs:
            code, typ = self.expr(node.slice)
            _need(typ == "int", "invalid xs index")
            return code + [8], "int"
        if isinstance(node, ast.BinOp) and type(node.op) in BIN:
            left, lt = self.expr(node.left)
            right, rt = self.expr(node.right)
            _need(lt == rt == "int", "integer operands required")
            return left + right + [BIN[type(node.op)]], "int"
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in CMP:
            left, lt = self.expr(node.left)
            right, rt = self.expr(node.comparators[0])
            _need(lt == rt == "int", "integer comparisons required")
            return left + right + [CMP[type(node.ops[0])]], "bool"
        if isinstance(node, ast.UnaryOp):
            value, typ = self.expr(node.operand)
            if isinstance(node.op, ast.Not):
                _need(typ == "bool", "not requires boolean")
                return value + [17], "bool"
            _need(isinstance(node.op, (ast.USub, ast.UAdd)) and typ == "int", "unsupported unary operator")
            return ([32] + value + [11] if isinstance(node.op, ast.USub) else value), "int"
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)) and len(node.values) >= 2:
            values = [self.expr(v) for v in node.values]
            _need(all(t == "bool" for _, t in values), "boolean operands required")
            code = values[0][0]
            op = 18 if isinstance(node.op, ast.And) else 19
            for nxt, _ in values[1:]:
                code += nxt + [op]
            return code, "bool"
        raise ValueError("unsupported expression")

    def body(self, nodes, mode):
        out = []
        for k, st in enumerate(nodes):
            out += self.stmt(st, mode)
            if isinstance(st, (ast.Break, ast.Return)):
                _need(k == len(nodes) - 1, "dead code")
        return out

    def stmt(self, st, mode):
        if isinstance(st, (ast.Assign, ast.AugAssign)):
            if isinstance(st, ast.AugAssign):
                _need(isinstance(st.target, ast.Name) and type(st.op) in BIN, "unsupported augmented assignment")
                target = st.target
                value = ast.BinOp(left=_name(target.id), op=st.op, right=st.value)
            else:
                _need(len(st.targets) == 1 and isinstance(st.targets[0], ast.Name), "unsupported assignment")
                target, value = st.targets[0], st.value
            name = target.id
            _need(name not in (self.xs, self.s) and name not in self.loops, "invalid assignment target")
            if name not in self.vars:
                _need(mode == "top" and len(self.vars) < 3, "new locals only at top level")
                self.vars[name] = LOCALS[len(self.vars)]
                self.initialized.add(name)
            code, typ = self.expr(value)
            _need(typ == "int", "locals are scalar integers")
            return code + [20 + LOCALS.index(self.vars[name])]
        if isinstance(st, ast.If):
            _need(not st.orelse and bool(st.body), "IF has no else")
            early = len(st.body) == 1 and isinstance(st.body[0], (ast.Return, ast.Break))
            _need(early or all(isinstance(x, (ast.Assign, ast.AugAssign)) for x in st.body), "unsupported IF body")
            pred, typ = self.expr(st.test)
            _need(typ == "bool", "IF requires boolean predicate")
            return pred + [23] + self.body(st.body, "if") + [24]
        if isinstance(st, ast.For):
            _need(isinstance(st.target, ast.Name) and not st.orelse and len(self.loops) < 2, "unsupported FOR")
            _need(isinstance(st.iter, ast.Call) and isinstance(st.iter.func, ast.Name) and st.iter.func.id == "range" and len(st.iter.args) == 1 and not st.iter.keywords, "only range(bound)")
            var = st.target.id
            _need(var not in self.loops and var not in self.vars and var not in (self.xs, self.s), "invalid loop variable")
            bound_node = st.iter.args[0]
            is_len = isinstance(bound_node, ast.Call) and isinstance(bound_node.func, ast.Name) and bound_node.func.id == "len" and len(bound_node.args) == 1 and isinstance(bound_node.args[0], ast.Name) and bound_node.args[0].id == self.xs
            is_outer = bool(self.loops) and isinstance(bound_node, ast.Name) and bound_node.id == self.loops[-1]
            _need(is_len or is_outer, "invalid range bound")
            bound, typ = self.expr(bound_node)
            _need(typ == "int", "invalid range bound")
            self.loops.append(var)
            body = self.body(st.body, "for")
            self.loops.pop()
            return bound + [25 + len(self.loops)] + body + [24]
        if isinstance(st, ast.Break):
            _need(self.loops and mode != "top", "break outside loop")
            return [27]
        if isinstance(st, ast.Return):
            _need(mode in ("top", "if") and isinstance(st.value, ast.Tuple) and len(st.value.elts) == 2, "RETURN needs value and state")
            left, lt = self.expr(st.value.elts[0])
            right, rt = self.expr(st.value.elts[1])
            _need(rt == "int", "return values must be scalar")
            return left + right + [28]
        raise ValueError("unsupported statement")


def encode(source):
    _need(isinstance(source, str), "source must be text")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("invalid source") from exc
    _need(len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef), "one function required")
    fn = tree.body[0]
    args = fn.args
    _need(fn.name == "solve" and not fn.decorator_list and not args.posonlyargs and len(args.args) == 2 and not args.vararg and not args.kwonlyargs and not args.kwarg and not args.defaults, "expected solve(xs, s)")
    _need(args.args[0].arg != args.args[1].arg and not fn.returns and not any(a.annotation for a in args.args), "invalid parameters")
    enc = _Encoder(args.args[0].arg, args.args[1].arg)
    tape = enc.body(fn.body, "top")
    _need(isinstance(fn.body[-1], ast.Return), "program must end with return")
    _need(len(tape) <= 96, "tape exceeds 96 tokens")
    decode(tape)
    return tape


def normalize(source):
    return ast.unparse(decode(encode(source)))


def _pe(node):
    if isinstance(node, ast.Constant):
        return str(node.value)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Subscript):
        return "(xs " + _pe(node.slice) + ")"
    if isinstance(node, ast.Call):
        return "(" + node.func.id + " " + " ".join(_pe(x) for x in node.args) + ")"
    if isinstance(node, ast.BinOp):
        op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}[type(node.op)]
        return "(" + op + " " + _pe(node.left) + " " + _pe(node.right) + ")"
    if isinstance(node, ast.Compare):
        op = {ast.Lt: "<", ast.Eq: "==", ast.Gt: ">", ast.NotEq: "!="}[type(node.ops[0])]
        return "(" + op + " " + _pe(node.left) + " " + _pe(node.comparators[0]) + ")"
    if isinstance(node, ast.UnaryOp):
        return "(not " + _pe(node.operand) + ")"
    if isinstance(node, ast.BoolOp):
        op = "and" if isinstance(node.op, ast.And) else "or"
        return "(" + op + " " + " ".join(_pe(x) for x in node.values) + ")"
    raise ValueError("invalid decoded expression")


def _ps(st):
    if isinstance(st, ast.Assign):
        return "(set " + st.targets[0].id + " " + _pe(st.value) + ")"
    if isinstance(st, ast.If):
        return "(if " + _pe(st.test) + (" " if st.body else "") + " ".join(_ps(x) for x in st.body) + ")"
    if isinstance(st, ast.For):
        return "(for " + st.target.id + " " + _pe(st.iter.args[0]) + " " + " ".join(_ps(x) for x in st.body) + ")"
    if isinstance(st, ast.Break):
        return "break"
    if isinstance(st, ast.Return):
        return "(return " + _pe(st.value.elts[0]) + " " + _pe(st.value.elts[1]) + ")"
    raise ValueError("invalid decoded statement")


def prefix(tape):
    tree = decode(tape)
    return "(program " + " ".join(_ps(st) for st in tree.body[0].body) + ")"


def _sexpr(text):
    _need(isinstance(text, str) and len(text) <= 10000, "invalid S-expression")
    tokens = re.findall(r"[()]|[^\s()]+", text)
    pos = 0

    def one(depth):
        nonlocal pos
        _need(pos < len(tokens) and depth <= 128, "malformed or deep S-expression")
        tok = tokens[pos]
        pos += 1
        if tok == "(":
            out = []
            while pos < len(tokens) and tokens[pos] != ")":
                out.append(one(depth + 1))
            _need(pos < len(tokens), "unclosed S-expression")
            pos += 1
            return out
        _need(tok != ")", "unexpected close parenthesis")
        return tok

    result = one(0)
    _need(pos == len(tokens), "trailing S-expression input")
    return result


def _ue(node, depth=0):
    _need(depth <= 128, "expression too deep")
    if isinstance(node, str):
        if node in ("s", "a", "b", "c", "i", "j"):
            return [{"s": 1, "a": 3, "b": 4, "c": 5, "i": 6, "j": 7}[node]]
        _need(re.fullmatch(r"0|[1-9][0-9]*", node) is not None and 0 <= int(node) <= 15, "unknown atom")
        return [32 + int(node)]
    _need(bool(node), "empty expression")
    op = node[0]
    if op == "len":
        _need(node == ["len", "xs"], "invalid len")
        return [2]
    if op == "xs":
        _need(len(node) == 2, "invalid xs load")
        return _ue(node[1], depth + 1) + [8]
    if op in ("abs", "not"):
        _need(len(node) == 2, "invalid unary expression")
        return _ue(node[1], depth + 1) + [{"abs": 9, "not": 17}[op]]
    codes = {"+": 10, "-": 11, "*": 12, "<": 13, "==": 14, ">": 15, "!=": 16, "and": 18, "or": 19}
    _need(op in codes and len(node) == 3, "unknown expression")
    return _ue(node[1], depth + 1) + _ue(node[2], depth + 1) + [codes[op]]


def _us(node, depth=0):
    _need(depth <= 128, "statement too deep")
    if node == "break":
        return [27]
    _need(isinstance(node, list) and bool(node), "invalid statement")
    op = node[0]
    if op == "set":
        _need(len(node) == 3 and node[1] in LOCALS, "invalid set")
        return _ue(node[2], depth + 1) + [20 + LOCALS.index(node[1])]
    if op == "return":
        _need(len(node) == 3, "invalid return")
        return _ue(node[1], depth + 1) + _ue(node[2], depth + 1) + [28]
    if op == "if":
        _need(len(node) >= 3, "invalid if")
        return _ue(node[1], depth + 1) + [23] + sum((_us(x, depth + 1) for x in node[2:]), []) + [24]
    if op == "for":
        _need(len(node) >= 4 and node[1] in ("i", "j"), "invalid for")
        return _ue(node[2], depth + 1) + [25 if node[1] == "i" else 26] + sum((_us(x, depth + 1) for x in node[3:]), []) + [24]
    raise ValueError("unknown statement")


def unprefix(text):
    try:
        tree = _sexpr(text)
        _need(isinstance(tree, list) and tree and tree[0] == "program", "program wrapper required")
        tape = sum((_us(st) for st in tree[1:]), [])
        decode(tape)
        return tape
    except (IndexError, RecursionError, TypeError) as exc:
        raise ValueError("malformed S-expression") from exc


if __name__ == "__main__":
    class RoundTripTests(unittest.TestCase):
        def test_canonical(self):
            source = "def solve(xs,s):\n a=s\n for i in range(len(xs)):\n  a=a+xs[i]\n return a,s\n"
            tape = [1, 20, 2, 25, 3, 6, 8, 10, 20, 24, 3, 1, 28]
            self.assertEqual(encode(source), tape)
            self.assertEqual(encode(ast.unparse(decode(tape))), tape)
            self.assertEqual(encode(normalize(source)), tape)
            self.assertEqual(unprefix(prefix(tape)), tape)

        def test_renamed_augmented_boolean(self):
            source = "def solve(values, initial):\n total=initial\n for k in range(len(values)):\n  if not (values[k] < 0) and (k != 0):\n   total += values[k]\n return total,initial\n"
            tape = encode(source)
            self.assertEqual(encode(normalize(source)), tape)
            self.assertEqual(unprefix(prefix(tape)), tape)
            self.assertIn("a = a + xs[i]", normalize(source))

        def test_nested_and_rejection(self):
            source = "def solve(v,q):\n a=q\n for x in range(len(v)):\n  for y in range(x):\n   a += v[y]\n return a,q\n"
            tape = encode(source)
            self.assertEqual(unprefix(prefix(tape)), tape)
            self.assertIn([7, 8], [tape[k:k+2] for k in range(len(tape)-1)])
            self.assertEqual(encode(normalize(source)), tape)
            for bad in ([0], [3, 1, 28], [2, 25, 24, 3, 1, 28], [1, 20] * 49):
                with self.assertRaises(ValueError):
                    decode(bad)
            with self.assertRaises(ValueError):
                encode("def solve(xs,s):\n return unknown,s\n")

    unittest.main()
