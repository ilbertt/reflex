import unittest

MIN_I32 = -2147483648
MAX_I32 = 2147483647
_AR = {10: "+", 11: "-", 12: "*"}
_CM = {13: "<", 14: "==", 15: ">", 16: "!="}
_LOC = {3: "a", 4: "b", 5: "c", 6: "i", 7: "j"}
_ST = {20: "a", 21: "b", 22: "c"}
_BANK = (
    ([], 0), ([], -1), ([], 1), ([0], 0), ([1, -1], 2), ([3, 1, 4], -5),
    ([-2, -3, 4], 7), ([0, 0, 0, 0], -8), ([15], 15), ([-15, 15], 0),
    ([1, 2, 3, 4, 5, 6], 9), ([MAX_I32, MIN_I32], 0), ([MIN_I32], MAX_I32),
    ([1] * 16, -1),
)

def _i32(n):
    return type(n) is int and MIN_I32 <= n <= MAX_I32

def _binop(stack, op, out, want):
    if len(stack) < 2:
        raise ValueError("underflow")
    r = stack.pop()
    l = stack.pop()
    if l[0] != want or r[0] != want:
        raise ValueError("type")
    stack.append((out, op, l, r))

def _block(toks, i, end_ok, init, active, cond, depth):
    if depth > 8:
        raise ValueError("depth")
    init, active = set(init), set(active)
    stack, body, dead, n = [], [], False, len(toks)
    while i < n:
        t = toks[i]
        if t == 24:
            if not end_ok or stack:
                raise ValueError("syntax")
            return body, i + 1
        if dead:
            raise ValueError("dead")
        i += 1
        if t == 1:
            stack.append(("int", "s"))
        elif t == 2:
            stack.append(("int", "len"))
        elif t in (3, 4, 5):
            name = _LOC[t]
            if name not in init:
                raise ValueError("uninit")
            stack.append(("int", "loc", name))
        elif t in (6, 7):
            name = _LOC[t]
            if name not in active:
                raise ValueError("uninit")
            stack.append(("int", "loc", name))
        elif 32 <= t <= 47:
            stack.append(("int", "lit", t - 32))
        elif t == 8:
            if not stack:
                raise ValueError("underflow")
            idx = stack.pop()
            if idx[0] != "int":
                raise ValueError("type")
            stack.append(("int", "xs", idx))
        elif t == 9:
            if not stack:
                raise ValueError("underflow")
            x = stack.pop()
            if x[0] != "int":
                raise ValueError("type")
            stack.append(("int", "abs", x))
        elif t == 17:
            if not stack:
                raise ValueError("underflow")
            x = stack.pop()
            if x[0] != "bool":
                raise ValueError("type")
            stack.append(("bool", "not", x))
        elif t in _AR:
            _binop(stack, _AR[t], "int", "int")
        elif t in _CM:
            _binop(stack, _CM[t], "bool", "int")
        elif t in (18, 19):
            _binop(stack, "and" if t == 18 else "or", "bool", "bool")
        elif t in _ST:
            if len(stack) != 1:
                raise ValueError("garbage")
            expr = stack.pop()
            if expr[0] != "int":
                raise ValueError("type")
            name = _ST[t]
            if cond and name not in init:
                raise ValueError("existing")
            init.add(name)
            body.append(("store", name, expr))
        elif t in (23, 25, 26):
            if len(stack) != 1:
                raise ValueError("garbage")
            top = stack.pop()
            if t == 23:
                if top[0] != "bool":
                    raise ValueError("pred")
                inner, i = _block(toks, i, True, init, active, True, depth + 1)
                if not inner:
                    raise ValueError("empty")
                body.append(("if", top, inner))
            else:
                var = "i" if t == 25 else "j"
                if var in active:
                    raise ValueError("nest")
                ok = top == ("int", "len") or (t == 26 and top == ("int", "loc", "i") and "i" in active)
                if not ok:
                    raise ValueError("bound")
                inner, i = _block(toks, i, True, init, active | {var}, False, depth + 1)
                if not inner:
                    raise ValueError("empty")
                body.append(("for", var, top, inner))
        elif t == 27:
            if stack or not active:
                raise ValueError("break")
            body.append(("break",))
            dead = True
        elif t == 28:
            if len(stack) != 2:
                raise ValueError("garbage")
            state, value = stack.pop(), stack.pop()
            if state[0] != "int":
                raise ValueError("type")
            body.append(("return", value, state))
            dead = True
        else:
            raise ValueError("unsupported")
    if end_ok:
        raise ValueError("unclosed")
    if stack or not body or body[-1][0] != "return":
        raise ValueError("return")
    return body, i

def _parse(tape):
    if type(tape) is not list or not tape or len(tape)>96:
        raise ValueError("tape")
    toks = []
    for t in tape:
        if type(t) is not int:
            raise ValueError("tape")
        toks.append(t)
    body, i = _block(toks, 0, False, set(), set(), False, 0)
    if i != len(toks):
        raise ValueError("syntax")
    return body

def _ev(node, env, xs, s, fuel):
    fuel[0] -= 1
    if fuel[0] < 0:
        raise ValueError("fuel")
    tag = node[1]
    if tag == "s":
        return s
    if tag == "len":
        return len(xs)
    if tag == "lit":
        return node[2]
    if tag == "loc":
        if node[2] not in env:
            raise ValueError("uninit")
        return env[node[2]]
    if tag in ("xs", "abs", "not"):
        x = _ev(node[2], env, xs, s, fuel)
        if x is None:
            return None
        if tag == "not":
            if type(x) is not bool:
                raise ValueError("type")
            return not x
        if type(x) is not int:
            raise ValueError("type")
        if tag == "abs":
            if x == MIN_I32:
                return None
            return -x if x < 0 else x
        if x < 0 or x >= len(xs):
            raise ValueError("oob")
        return xs[x]
    l = _ev(node[2], env, xs, s, fuel)
    if l is None:
        return None
    r = _ev(node[3], env, xs, s, fuel)
    if r is None:
        return None
    if tag in ("and", "or"):
        if type(l) is not bool or type(r) is not bool:
            raise ValueError("type")
        return (l and r) if tag == "and" else (l or r)
    if type(l) is not int or type(r) is not int:
        raise ValueError("type")
    if tag == "+":
        v = l + r
    elif tag == "-":
        v = l - r
    elif tag == "*":
        v = l * r
    elif tag == "<":
        return l < r
    elif tag == ">":
        return l > r
    elif tag == "==":
        return l == r
    elif tag == "!=":
        return l != r
    else:
        raise ValueError("unsupported")
    if v < MIN_I32 or v > MAX_I32:
        return None
    return v

def _run(body, env, xs, s, fuel):
    for stmt in body:
        k = stmt[0]
        if k == "store":
            v = _ev(stmt[2], env, xs, s, fuel)
            if v is None:
                return "O"
            if type(v) is not int:
                raise ValueError("type")
            env[stmt[1]] = v
        elif k == "if":
            p = _ev(stmt[1], env, xs, s, fuel)
            if p is None:
                return "O"
            if type(p) is not bool:
                raise ValueError("type")
            if p:
                r = _run(stmt[2], env, xs, s, fuel)
                if r is not None:
                    return r
        elif k == "for":
            b = _ev(stmt[2], env, xs, s, fuel)
            if b is None:
                return "O"
            if type(b) is not int or not 0 <= b <= 64:
                raise ValueError("bound")
            for idx in range(b):
                fuel[0] -= 1
                if fuel[0] < 0:
                    raise ValueError("fuel")
                env[stmt[1]] = idx
                r = _run(stmt[3], env, xs, s, fuel)
                if r == "B":
                    break
                if r is not None:
                    return r
        elif k == "break":
            return "B"
        elif k == "return":
            val = _ev(stmt[1], env, xs, s, fuel)
            if val is None:
                return "O"
            st = _ev(stmt[2], env, xs, s, fuel)
            if st is None:
                return "O"
            if type(st) is not int:
                raise ValueError("type")
            return ("R", int(val), st)
        else:
            raise ValueError("unsupported")
    return None

def execute(tape, xs, s):
    if not _i32(s) or type(xs) is not list or len(xs) > 64 or any(not _i32(x) for x in xs):
        raise ValueError("input")
    body = _parse(tape)
    res = _run(body, {}, xs, s, [100000])
    if res == "O":
        return None
    if not isinstance(res, tuple) or res[0] != "R":
        raise ValueError("return")
    return (res[1], res[2])

def _assigned(body):
    seen = []
    def walk(b):
        for s in b:
            if s[0] == "store" and s[1] not in seen:
                seen.append(s[1])
            elif s[0] == "if":
                walk(s[2])
            elif s[0] == "for":
                walk(s[3])
    walk(body)
    return seen

def _sx(node, env, phis):
    tag = node[1]
    if tag in ("s", "len"):
        return (tag,)
    if tag == "lit":
        return ("lit", node[2])
    if tag == "loc":
        n = node[2]
        if n in phis:
            return phis[n]
        if n not in env:
            raise ValueError("uninit")
        return env[n]
    if tag in ("xs", "abs", "not"):
        return (tag, _sx(node[2], env, phis))
    return (tag, _sx(node[2], env, phis), _sx(node[3], env, phis))

def _cur(nm, env, phis):
    if nm in phis:
        return phis[nm]
    if nm not in env:
        raise ValueError("uninit")
    return env[nm]

def _norm(body, env, phis, vids, kids):
    env, phis = dict(env), dict(phis)
    out, dirty = [], False
    for stmt in body:
        k = stmt[0]
        if k == "store":
            ex = _sx(stmt[2], env, phis)
            vid = vids.setdefault(stmt[1], "v%d" % len(vids))
            if dirty:
                out.append(("store", vid, ex))
                env[stmt[1]] = ("var", vid)
            else:
                env[stmt[1]] = ex
            phis.pop(stmt[1], None)
        elif k == "return":
            out.append(("return", _sx(stmt[1], env, phis), _sx(stmt[2], env, phis)))
            return out, env, "return"
        elif k == "break":
            out.append(("break",))
            return out, env, "break"
        elif k == "if":
            pred = _sx(stmt[1], env, phis)
            t_out, t_env, abr = _norm(stmt[2], env, phis, vids, kids)
            if abr == "break" or any(x[0] in ("break", "for") for x in t_out):
                out.append(("if", pred, tuple(t_out)))
                dirty = True
            elif t_out:
                out.append(("if", pred, tuple(t_out)))
            else:
                for nm in _assigned(stmt[2]):
                    env[nm] = ("ite", pred, t_env[nm], _cur(nm, env, phis))
                    phis.pop(nm, None)
        elif k == "for":
            var, bound, inner = stmt[1], stmt[2], stmt[3]
            kn = kids.setdefault(var, "k%d" % len(kids))
            bsym = _sx(bound, env, phis)
            assigned = _assigned(inner)
            for nm in assigned:
                vids.setdefault(nm, "v%d" % len(vids))
            ph2 = dict(phis)
            ph2[var] = ("idx", kn)
            for nm in assigned:
                ph2[nm] = ("phi", kn, vids[nm])
            i_out, i_env, _abr = _norm(inner, env, ph2, vids, kids)
            if i_out:
                out.append(("for", kn, bsym, tuple(i_out)))
                dirty = True
                for nm in assigned:
                    env[nm] = ("var", vids[nm])
                    phis.pop(nm, None)
            else:
                for nm in assigned:
                    env[nm] = ("fold", kn, bsym, _cur(nm, env, phis), i_env[nm], vids[nm])
                    phis.pop(nm, None)
        else:
            raise ValueError("unsupported")
    return out, env, None

def fingerprint(tape):
    body = _parse(tape)
    out, _env, abr = _norm(body, {}, {}, {}, {})
    if abr != "return":
        raise ValueError("return")
    return tuple(out)

def signature(tape):
    _parse(tape)
    rows = []
    for xs, s in _BANK:
        try:
            r = execute(tape, list(xs), s)
        except ValueError:
            rows.append(("E",))
        else:
            rows.append(("N",) if r is None else ("R", r[0], r[1]))
    return tuple(rows)

def audit(splits):
    if type(splits) is not dict:
        raise ValueError("splits")
    pre = {}
    for name, recs in splits.items():
        if type(name) is not str or type(recs) is not list:
            raise ValueError("splits")
        syn, df, beh = set(), set(), set()
        for rec in recs:
            if type(rec) is not dict or type(rec.get("tape")) is not list:
                raise ValueError("record")
            tape = tuple(rec["tape"])
            syn.add(tape)
            df.add(fingerprint(rec["tape"]))
            beh.add(signature(rec["tape"]))
        pre[name] = (syn, df, beh)
    out = {}
    names = sorted(pre)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            sa, da, ba = pre[a]
            sb, db, bb = pre[b]
            out[a + "|" + b] = {
                "syntax": len(sa & sb),
                "dataflow": len(da & db),
                "behavior": len(ba & bb),
            }
    return out

class OracleTests(unittest.TestCase):
    def test_canonical_and_rename(self):
        t = [1, 20, 2, 25, 3, 6, 8, 10, 20, 24, 3, 1, 28]
        self.assertEqual(execute(t, [1, 2, 3], 10), (16, 10))
        u = [1, 21, 2, 26, 4, 7, 8, 10, 21, 24, 4, 1, 28]
        self.assertEqual(fingerprint(t), fingerprint(u))
        self.assertEqual(signature(t), signature(u))

    def test_traps(self):
        self.assertIsNone(execute([1, 9, 20, 3, 1, 28], [], MIN_I32))
        self.assertIsNone(execute([1, 33, 11, 20, 3, 1, 28], [], MIN_I32))
        self.assertEqual(execute([1, 9, 20, 3, 1, 28], [], -4), (4, -4))
        self.assertRaises(ValueError, execute, [32, 8, 20, 3, 1, 28], [], 0)
        self.assertRaises(ValueError, execute, [1, 28], [], 0)

    def test_operand_binding(self):
        left = [1, 32, 8, 11, 20, 3, 1, 28]
        right = [32, 8, 1, 11, 20, 3, 1, 28]
        self.assertEqual(execute(left, [3], 10), (7, 10))
        self.assertEqual(execute(right, [3], 10), (-7, 10))

    def test_control_mutation(self):
        early = [1, 32, 13, 23, 32, 1, 28, 24, 1, 1, 28]
        self.assertEqual(execute(early, [], -5), (0, -5))
        self.assertEqual(execute(early, [], 5), (5, 5))
        br = [32, 20, 2, 25, 6, 32, 15, 23, 27, 24, 3, 6, 8, 10, 20, 24, 3, 1, 28]
        self.assertEqual(execute(br, [4, 9, 1], 1), (4, 1))
        self.assertEqual(execute(br, [], 1), (0, 1))

    def test_rollback(self):
        xs = [MAX_I32, 1]
        tape = [1, 20, 2, 25, 3, 6, 8, 10, 20, 24, 3, 1, 28]
        self.assertIsNone(execute(tape, xs, 0))
        self.assertEqual(xs, [MAX_I32, 1])
        self.assertEqual(execute(tape, [1, 2], 3), (6, 3))
        pair = audit({"p": [{"tape": tape, "source": "a"}], "q": [{"tape": tape, "source": "b"}]})
        self.assertEqual(pair["p|q"]["syntax"], 1)
        self.assertEqual(pair["p|q"]["behavior"], 1)

if __name__ == "__main__":
    unittest.main()
