import random
import unittest
LO = -2147483648
HI = 2147483647
def _i32(v):
    if type(v) is not int or v < LO or v > HI:
        raise ValueError("i32")
    return v
def _div(a, b):
    if b == 0 or (a == LO and b == -1):
        raise ValueError("div")
    q = abs(a) // abs(b)
    return -q if (a < 0) != (b < 0) else q
def _mod(a, b):
    if b == 0:
        raise ValueError("div")
    if a == LO and b == -1:
        return 0
    return a - _div(a, b) * b
_NEED = {1:0,2:0,3:0,4:0,5:0,6:0,7:2,8:2,9:2,10:2,11:2,12:2,13:2,14:2,15:2,16:2,17:1,18:3,19:1,20:1,21:1,22:0}
_OUT = {1:1,2:1,3:1,4:1,5:1,6:1,7:1,8:1,9:1,10:1,11:1,12:1,13:1,14:1,15:1,16:1,17:1,18:1,19:1,20:1,21:2,22:0}
def _check_tape(tape):
    if type(tape) is not list or not tape or len(tape) > 40:
        raise ValueError("tape")
    depth = ended = 0
    for ins in tape:
        if type(ins) is not list or len(ins) != 2 or type(ins[0]) is not int or type(ins[1]) is not int:
            raise ValueError("ins")
        op, arg = ins
        if ended or op not in _NEED:
            raise ValueError("op")
        if op == 22:
            if arg or depth != 1:
                raise ValueError("end")
            ended = 1
            continue
        if op not in (1, 2) and arg:
            raise ValueError("arg")
        if op == 2:
            _i32(arg)
        if depth < _NEED[op]:
            raise ValueError("under")
        depth = depth - _NEED[op] + _OUT[op]
        if depth > 10:
            raise ValueError("stack")
    if not ended:
        raise ValueError("end")
def _exec(tape, row, index, length, acc, month, types):
    st = []
    for op, arg in tape:
        if op == 1:
            if arg < 0 or arg >= len(types) or types[arg] not in (1, 3) or arg >= len(row):
                raise ValueError("field")
            st.append(row[arg])
        elif op == 2:
            st.append(arg)
        elif op == 3:
            st.append(acc)
        elif op == 4:
            st.append(_i32(length))
        elif op == 5:
            st.append(_i32(index))
        elif op == 6:
            st.append(month)
        elif op == 21:
            if not st or len(st) >= 10:
                raise ValueError("stack")
            st.append(st[-1])
        elif op == 17:
            st.append(int(st.pop() == 0))
        elif op in (19, 20):
            a = st.pop()
            if a == LO:
                raise ValueError("overflow")
            st.append(-a if a < 0 or op == 20 else a)
        elif op == 18:
            no, yes, cond = st.pop(), st.pop(), st.pop()
            st.append(yes if cond else no)
        elif op == 22:
            if len(st) != 1:
                raise ValueError("end")
            return st[0]
        else:
            b, a = st.pop(), st.pop()
            if op == 7: r = a + b
            elif op == 8: r = a - b
            elif op == 9: r = a * b
            elif op == 10: r = _div(a, b)
            elif op == 11: r = _mod(a, b)
            elif op == 12: r = int(a < b)
            elif op == 13: r = int(a == b)
            elif op == 14: r = int(a > b)
            elif op == 15: r = int(a != 0 and b != 0)
            elif op == 16: r = int(a != 0 or b != 0)
            else:
                raise ValueError("op")
            st.append(_i32(r))
        if len(st) > 10:
            raise ValueError("stack")
    raise ValueError("end")
def evaluate(tape, rows, types, mode, seed=0, month=202612):
    seed, month = _i32(seed), _i32(month)
    if type(mode) is not int or mode not in (0, 1):
        raise ValueError("mode")
    if type(types) is not list or any(type(t) is not int for t in types):
        raise ValueError("types")
    if type(rows) is not list:
        raise ValueError("rows")
    for row in rows:
        if type(row) is not list:
            raise ValueError("row")
        for v in row:
            _i32(v)
    _check_tape(tape)
    if len(rows)>32 or len(types)>6 or any(len(row)!=len(types) for row in rows):
        raise ValueError("table shape")
    for op,k in tape:
        if op==1 and (not 0<=k<len(types) or types[k] not in (1,3)):
            raise ValueError("field scope")
    if mode == 1 and not rows:
        return seed
    n = len(rows)
    if mode == 0:
        if n:
            return _exec(tape, rows[-1], n - 1, n, seed, month, types)
        return _exec(tape, [0] * len(types), 0, 0, seed, month, types)
    acc = seed
    for i, row in enumerate(rows):
        acc = _exec(tape, row, i, n, acc, month, types)
    return acc
def cases(seed=24, n=300):
    rng = random.Random(seed)
    out, bins = [], (7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
    def put(tape, rows, types, mode, sd, month):
        d = {"tape": tape, "rows": rows, "types": types, "mode": mode, "seed": sd, "month": month}
        try:
            d["expected"] = evaluate(tape, rows, types, mode, sd, month)
        except ValueError:
            d["expected"] = None
        out.append(d)
    fixed = [
        ([[2, 42], [22, 0]], [], [], 0, 0, 202612), ([[2, -17], [22, 0]], [], [], 0, 0, 202612),
        ([[2, 5], [2, 3], [8, 0], [22, 0]], [], [], 0, 0, 202612), ([[2, 3], [2, 5], [8, 0], [22, 0]], [], [], 0, 0, 202612),
        ([[2, -5], [2, 2], [10, 0], [22, 0]], [], [], 0, 0, 202612), ([[2, 5], [2, -2], [10, 0], [22, 0]], [], [], 0, 0, 202612),
        ([[2, -5], [2, -2], [11, 0], [22, 0]], [], [], 0, 0, 202612), ([[2, 5], [2, -2], [11, 0], [22, 0]], [], [], 0, 0, 202612),
        ([[2, HI], [2, 1], [7, 0], [22, 0]], [], [], 0, 0, 202612), ([[2, LO], [2, -1], [9, 0], [22, 0]], [], [], 0, 0, 202612),
        ([[2, LO], [20, 0], [22, 0]], [], [], 0, 0, 202612), ([[2, LO], [19, 0], [22, 0]], [], [], 0, 0, 202612),
        ([[2, 0], [2, 7], [2, 9], [18, 0], [22, 0]], [], [], 0, 0, 202612), ([[2, 2], [2, 7], [2, 9], [18, 0], [22, 0]], [], [], 0, 0, 202612),
        ([[3, 0], [1, 0], [7, 0], [22, 0]], [[1], [2], [3]], [1], 1, 10, 202612), ([[3, 0], [1, 0], [9, 0], [22, 0]], [[2], [-3], [4]], [1], 1, 1, 202612),
        ([[5, 0], [3, 0], [7, 0], [22, 0]], [[0], [0], [0]], [1], 1, 0, 202612), ([[2, 1], [22, 0]], [], [], 1, 99, 202612),
        ([[1, 0], [1, 1], [7, 0], [22, 0]], [], [1, 3], 0, 0, 202612), ([[1, 0], [22, 0]], [[4], [-8]], [1], 0, 0, 202612),
        ([[1, 0], [22, 0]], [[8]], [2], 0, 0, 202612), ([[1, 0], [22, 0]], [[8]], [9], 0, 0, 202612),
        ([[99, 0], [22, 0]], [], [], 1, 4, 202612), ([[7, 1], [22, 0]], [], [], 0, 0, 202612),
        ([[2, 1], [2, 0], [10, 0], [22, 0]], [], [], 0, 0, 202612), ([[2, 1], [2, 0], [11, 0], [22, 0]], [], [], 0, 0, 202612),
        ([[6, 0], [22, 0]], [], [], 0, 3, 199901), ([[4, 0], [22, 0]], [], [], 0, 0, 202612),
        ([[5, 0], [22, 0]], [], [], 0, 0, 202612), ([[2, -4], [17, 0], [22, 0]], [], [], 0, 0, 202612),
        ([[2, 2], [2, 0], [15, 0], [22, 0]], [], [], 0, 0, 202612), ([[2, 0], [2, -1], [16, 0], [22, 0]], [], [], 0, 0, 202612),
        ([[2, 4], [2, 4], [13, 0], [22, 0]], [], [], 0, 0, 202612), ([[2, 3], [2, -1], [14, 0], [22, 0]], [], [], 0, 0, 202612),
        ([[2, -1], [2, 3], [12, 0], [22, 0]], [], [], 0, 0, 202612), ([[2, 8], [21, 0], [8, 0], [22, 0]], [], [], 0, 0, 202612),
        ([[2, -5], [19, 0], [22, 0]], [], [], 0, 0, 202612), ([[1, 0], [22, 0]], [[20260131]], [3], 0, 0, 202601),
        ([[2, 1] for _ in range(11)] + [[22, 0]], [], [], 0, 0, 202612), ([], [], [], 0, 0, 202612),
        ([[22, 0]], [], [], 0, 0, 202612), ([[2, 1], [22, 0]], [], [], 2, 0, 202612),
        ([[2, HI + 1], [22, 0]], [], [], 0, 0, 202612), ([[21, 0], [22, 0]], [], [], 0, 0, 202612),
        ([[1, -1], [22, 0]], [[3]], [1], 0, 0, 202612), ([[2, 1], [22, 0], [17, 0], [22, 0]], [], [], 0, 0, 202612),
    ]
    for item in fixed:
        put(*item)
    while len(out) < n:
        k = rng.randrange(6)
        month = rng.choice((202612, 202601, 200001))
        sd = rng.randint(-20, 20)
        mode = rng.randrange(2)
        if k == 0:
            put([[rng.choice((0, 23, 99, -3, 31)), 0], [22, 0]], [], [], mode, sd, month)
        elif k == 1:
            put([[rng.choice(bins), rng.choice((1, -2, 4))], [22, 0]], [], [], mode, sd, month)
        elif k == 2:
            put([[1, 0], [22, 0]], [[rng.randint(-9, 9)]], [rng.choice((2, 0, 4, 7))], mode, sd, month)
        elif k == 3:
            a = rng.choice((HI, LO, 99999, -99999, 0, 1, -1, 12))
            b = rng.choice((HI, LO, -1, 0, 2, -2, 3))
            if rng.randrange(2):
                a, b = b, a
            put([[2, a], [2, b], [rng.choice(bins), 0], [22, 0]], [], [], 0, sd, month)
        elif k == 4:
            put([[2, rng.randint(-80, 80)], [22, 0]], [], [], 1, sd, month)
        else:
            nc = rng.randint(1, 3)
            types = [rng.choice((1, 1, 1, 3, 2)) for _ in range(nc)]
            nr = rng.randint(0, 5)
            rows = [[rng.randint(-15, 40) for _ in range(nc)] for _ in range(nr)]
            tape, depth = [], 0
            for _ in range(rng.randint(1, 10)):
                opts = []
                if depth < 10:
                    opts += [1, 2, 3, 4, 5, 6]
                if 1 <= depth < 10:
                    opts += [17, 19, 20, 21]
                if depth >= 2:
                    opts += list(bins)
                if depth >= 3:
                    opts.append(18)
                op = rng.choice(opts)
                arg = rng.randint(-40, 40) if op == 2 else (rng.randrange(nc) if op == 1 else 0)
                tape.append([op, arg])
                depth += _OUT[op] - _NEED[op]
            while depth > 1:
                tape.append([rng.choice((7, 8, 12, 13)), 0])
                depth -= 1
            if depth == 0:
                tape.append([2, rng.randint(-5, 5)])
            tape.append([22, 0])
            put(tape, rows, types, mode, sd, month)
    return out[:n]
class OracleTests(unittest.TestCase):
    def test_oracle(self):
        e = evaluate
        self.assertEqual(e([[2, 42], [22, 0]], [], [], 0), 42)
        self.assertEqual(e([[2, 3], [2, 5], [8, 0], [22, 0]], [], [], 0), -2)
        self.assertEqual(e([[2, -5], [2, 2], [10, 0], [22, 0]], [], [], 0), -2)
        self.assertEqual(e([[2, -5], [2, -2], [11, 0], [22, 0]], [], [], 0), -1)
        self.assertEqual(e([[2, 0], [2, 7], [2, 9], [18, 0], [22, 0]], [], [], 0), 9)
        self.assertEqual(e([[3, 0], [1, 0], [7, 0], [22, 0]], [[1], [2], [3]], [1], 1, 10), 16)
        self.assertEqual(e([[3, 0], [1, 0], [9, 0], [22, 0]], [[2], [-3], [4]], [1], 1, 1), -24)
        self.assertEqual(e([[2, 9], [22, 0]], [], [], 1, seed=5), 5)
        self.assertEqual(e([[1, 0], [22, 0]], [], [1], 0), 0)
        self.assertEqual(e([[1, 0], [22, 0]], [[4], [-8]], [1], 0), -8)
        self.assertEqual(e([[5, 0], [3, 0], [7, 0], [22, 0]], [[0], [0], [0]], [1], 1), 3)
        for args in (([[2, 1], [2, 0], [10, 0], [22, 0]], [], [], 0), ([[2, LO], [19, 0], [22, 0]], [], [], 0), ([[1, 0], [22, 0]], [[1]], [2], 0), ([[23, 0], [22, 0]], [], [], 0), ([], [], [], 0)):
            with self.assertRaises(ValueError):
                e(*args)
        seen = cases()
        self.assertEqual(len(seen), 300)
        self.assertEqual(cases(), seen)
        self.assertTrue(any(c["expected"] is None for c in seen) and any(type(c["expected"]) is int for c in seen))
        for c in seen:
            self.assertEqual(set(c), {"tape", "rows", "types", "mode", "seed", "month", "expected"})
            try:
                got = e(c["tape"], c["rows"], c["types"], c["mode"], c["seed"], c["month"])
            except ValueError:
                got = None
            self.assertEqual(got, c["expected"])
if __name__ == "__main__":
    unittest.main()
