"""Independent G18 safety and layout checks. VM only; no predicted source.

CLI: python -m experiments.native_modality_v19.verify PAIRS RESULT_JSON
"""
import json
import random
import sys
import tempfile
from pathlib import Path

from experiments.native_modality_v17.corpus.build import engines
from reflex.graph import lower

_ROLES = ("", "D", "DR", "D", "S", "DI", "DSS", "DSS", "DSS", "DSS",
          "DSS", "DV", "DFV", "S", "L", "SLL", "DSK", "R", "DRS",
          "RSS", "DSS", "DSS", "FK", "L", "DK", "EV")
_PURE = frozenset((5, 9, 10))
_LO, _HI = -2147483648, 2147483647
_SPAN = (_LO, _LO + 1, -2, -1, 0, 1, 2, _HI - 1, _HI)
_EXTRA = ((-5, 2), (-5, -2), (5, -2), (-7, 3))


def _derange(items, rng):
    items = list(items)
    if len(items) < 2:
        return items
    for _ in range(6):
        perm = rng.sample(items, len(items))
        if perm != items:
            return perm
    perm = items[:]
    perm[0], perm[1] = perm[1], perm[0]
    return perm


def _roles(op):
    return _ROLES[op] if 1 <= op <= 25 else ""


def _map_values(block, rng):
    seen = []
    for row in block:
        if _roles(row[0])[:1] == "D" and row[1] not in seen:
            seen.append(row[1])
    mp = dict(zip(seen, _derange(seen, rng)))
    out = []
    for row in block:
        nxt = row[:]
        for i, role in enumerate(_roles(nxt[0]), 1):
            if role in "DSRV":
                nxt[i] = mp[nxt[i]]
        out.append(nxt)
    return out


def _map_labels(block, mp):
    out = []
    for row in block:
        nxt = row[:]
        if nxt[0] in (14, 23):
            nxt[1] = mp.get(nxt[1], nxt[1])
        elif nxt[0] == 15:
            nxt[2] = mp.get(nxt[2], nxt[2])
            nxt[3] = mp.get(nxt[3], nxt[3])
        out.append(nxt)
    return out


def _indep(a, b):
    def du(row):
        roles = _roles(row[0])
        dest = row[1] if roles[:1] == "D" else None
        uses = [row[i] for i, role in enumerate(roles, 1) if role in "SRV"]
        return dest, uses
    da, ua = du(a)
    db, ub = du(b)
    if da is not None and (da in ub or da == db):
        return False
    return not (db is not None and db in ua)


def _swap_pure(block, rng):
    if not block or block[-1][0] not in (13, 14, 15):
        return block
    i = 1
    while i < len(block) - 1 and block[i][0] == 24:
        i += 1
    j = len(block) - 1
    while j > i and block[j - 1][0] == 25:
        j -= 1
    body = block[i:j]
    for _ in range(3):
        if len(body) < 2:
            break
        k = rng.randrange(len(body) - 1)
        a, b = body[k], body[k + 1]
        if a[0] in _PURE and b[0] in _PURE and _indep(a, b):
            body[k], body[k + 1] = b, a
    return block[:i] + body + block[j:]


def _transform(actions, seed, reorder, nodes):
    rng = random.Random(int(seed))
    rows = [[int(x) for x in row] for row in actions]
    groups, cur = [], []
    for row in rows:
        if row[0] == 22 and cur:
            groups.append(cur)
            cur = [row]
        else:
            cur.append(row)
    if cur:
        groups.append(cur)
    out = []
    for group in groups:
        blocks, cur = [], []
        for row in group[1:]:
            if row[0] == 23 and cur:
                blocks.append(cur)
                cur = [row]
            else:
                cur.append(row)
        if cur:
            blocks.append(cur)
        blocks = [_map_values(b, rng) for b in blocks]
        labels = [b[0][1] for b in blocks if b and b[0][0] == 23 and b[0][1] != 0]
        mp = dict(zip(labels, _derange(labels, rng)))
        blocks = [_map_labels(b, mp) for b in blocks]
        zero = [b for b in blocks if b and b[0][1] == 0]
        other = [b for b in blocks if not b or b[0][1] != 0]
        if reorder and len(other) >= 2:
            before = [id(b) for b in other]
            rng.shuffle(other)
            if [id(b) for b in other] == before:
                other.append(other.pop(0))
        if nodes and rng.randrange(2):
            zero = [_swap_pure(b, rng) for b in zero]
            other = [_swap_pure(b, rng) for b in other]
        out.append(group[0])
        for block in zero + other:
            out.extend(block)
    if len(out) != len(rows):
        raise RuntimeError("relabel changed row count")
    return out


def relabel(actions, seed: int):
    """Value and non-entry block perms, block reorder, optional pure swaps."""
    return _transform(actions, seed, True, True)


def _tdiv(a, b):
    if b == 0:
        return None, 9
    q = abs(a) // abs(b)
    if (a < 0) != (b < 0):
        q = -q
    if q < _LO or q > _HI:
        return None, 6
    return q, 0


def _arith(op, a, b):
    if op == 20:
        return _tdiv(a, b)
    if op == 21:
        if a == _LO and b == -1:
            return 0, 0
        q, rc = _tdiv(a, b)
        return (None, rc) if rc else (a - q * b, 0)
    if op in (9, 10):
        return (1 if (a < b if op == 9 else a == b) else 0), 0
    r = a + b if op == 6 else a - b if op == 7 else a * b
    return (None, 6) if r < _LO or r > _HI else (r, 0)


def _same(a, b):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _cases(pair):
    found = []
    for key, val in pair.items():
        if key in ("actions", "id") or not isinstance(val, list) or not val:
            continue
        row = val[0]
        if (isinstance(row, (list, tuple)) and len(row) >= 6
                and isinstance(row[0], (list, tuple)) and type(row[2]) is int):
            found.extend(val)
    return found


def _state0(pairs):
    for pair in pairs:
        if isinstance(pair, dict):
            for case in _cases(pair):
                st = case[1]
                if isinstance(st, int):
                    return 0
                if isinstance(st, list):
                    return [0] * len(st)
    return [0] * 8


def _g(*rows):
    return [[22, 0, 1, 0, 0, 0], [23, 0, 0, 0, 0, 0], [24, 0, 1, 0, 0, 0], *rows]


def _bin(op):
    return _g([5, 1, 0, 0, 0, 0], [5, 2, 1, 0, 0, 0], [18, 3, 0, 1, 0, 0],
              [18, 4, 0, 2, 0, 0], [op, 5, 3, 4, 0, 0], [13, 5, 0, 0, 0, 0])


def _fail(fails, msg):
    if len(fails) < 32:
        fails.append(msg)
    elif len(fails) == 32:
        fails.append("further failures omitted")


def _expect(run, actions, xs, st, pred, fails, tag):
    try:
        got = run(lower(actions), xs, st)
    except Exception as exc:
        _fail(fails, f"{tag}: {exc}")
        return
    if not isinstance(got, (list, tuple)) or len(got) < 4 or not pred(got):
        _fail(fails, f"{tag}: {None if not isinstance(got, (list, tuple)) else got[:4]!r}")
        return
    for seed in (1, 2):
        try:
            alt = run(lower(relabel(actions, seed)), xs, st)
        except Exception as exc:
            _fail(fails, f"{tag} relabel{seed}: {exc}")
            continue
        if not _same(alt[:4], got[:4]):
            _fail(fails, f"{tag} relabel{seed}: {alt[:4]!r}")
    try:
        if lower(_transform(actions, 1, False, False)) != lower(actions):
            _fail(fails, f"{tag} layout")
    except Exception as exc:
        _fail(fails, f"{tag} layout: {exc}")


def _quiet(rc, st, xs):
    return lambda g, rc=rc: g[0] == rc and _same(g[2], st) and _same(g[3], xs)


def _value(y, st, xs):
    return lambda g, y=y: g[0] == 0 and g[1] == y and _same(g[2], st) and _same(g[3], xs)


def _graphs():
    spin = _g([14, 1, 0, 0, 0, 0], [23, 1, 0, 0, 0, 0], [14, 1, 0, 0, 0, 0])
    jz = _g([5, 1, 0, 0, 0, 0], [18, 2, 0, 1, 0, 0], [15, 2, 1, 2, 0, 0],
            [23, 1, 0, 0, 0, 0], [5, 0, 3, 0, 0, 0], [13, 0, 0, 0, 0, 0],
            [23, 2, 0, 0, 0, 0], [5, 0, 4, 0, 0, 0], [13, 0, 0, 0, 0, 0])
    swap = _g([5, 1, 3, 0, 0, 0], [5, 2, 5, 0, 0, 0], [25, 0, 1, 0, 0, 0],
              [25, 0, 2, 0, 0, 0], [14, 1, 0, 0, 0, 0],
              [23, 1, 0, 0, 0, 0], [24, 0, 0, 0, 0, 0], [24, 1, 0, 0, 0, 0],
              [25, 0, 1, 0, 0, 0], [25, 0, 0, 0, 0, 0], [14, 2, 0, 0, 0, 0],
              [23, 2, 0, 0, 0, 0], [24, 0, 0, 0, 0, 0], [24, 1, 0, 0, 0, 0],
              [13, 0, 0, 0, 0, 0])
    call = _g([5, 1, 41, 0, 0, 0], [12, 2, 1, 1, 0, 0], [13, 2, 0, 0, 0, 0],
              [22, 1, 0, 0, 0, 0], [23, 0, 0, 0, 0, 0], [24, 0, 0, 0, 0, 0],
              [5, 1, 1, 0, 0, 0], [6, 2, 0, 1, 0, 0], [13, 2, 0, 0, 0, 0])
    clen = _g([12, 1, 1, 0, 0, 0], [13, 1, 0, 0, 0, 0],
              [22, 1, 1, 0, 0, 0], [23, 0, 0, 0, 0, 0], [24, 0, 1, 0, 0, 0],
              [2, 1, 0, 0, 0, 0], [13, 1, 0, 0, 0, 0])
    fact = _g([5, 1, 0, 0, 0, 0], [18, 2, 0, 1, 0, 0], [12, 3, 1, 2, 0, 0],
              [13, 3, 0, 0, 0, 0],
              [22, 1, 0, 0, 0, 0], [23, 0, 0, 0, 0, 0], [24, 0, 0, 0, 0, 0],
              [5, 1, 0, 0, 0, 0], [10, 2, 0, 1, 0, 0], [25, 0, 0, 0, 0, 0],
              [15, 2, 1, 2, 0, 0],
              [23, 1, 0, 0, 0, 0], [24, 0, 0, 0, 0, 0], [5, 1, 1, 0, 0, 0],
              [7, 2, 0, 1, 0, 0], [12, 3, 1, 2, 0, 0], [8, 4, 0, 3, 0, 0],
              [13, 4, 0, 0, 0, 0],
              [23, 2, 0, 0, 0, 0], [5, 0, 1, 0, 0, 0], [13, 0, 0, 0, 0, 0])
    deep = _g([5, 1, 0, 0, 0, 0], [18, 2, 0, 1, 0, 0], [12, 3, 1, 2, 0, 0],
              [13, 3, 0, 0, 0, 0],
              [22, 1, 0, 0, 0, 0], [23, 0, 0, 0, 0, 0], [24, 0, 0, 0, 0, 0],
              [5, 1, 0, 0, 0, 0], [10, 2, 0, 1, 0, 0], [25, 0, 0, 0, 0, 0],
              [15, 2, 1, 2, 0, 0],
              [23, 1, 0, 0, 0, 0], [24, 0, 0, 0, 0, 0], [5, 1, 1, 0, 0, 0],
              [7, 2, 0, 1, 0, 0], [12, 3, 1, 2, 0, 0], [13, 3, 0, 0, 0, 0],
              [23, 2, 0, 0, 0, 0], [5, 0, 7, 0, 0, 0], [13, 0, 0, 0, 0, 0])
    loop = _g([5, 1, 0, 0, 0, 0], [18, 2, 0, 1, 0, 0], [5, 3, 0, 0, 0, 0],
              [25, 0, 2, 0, 0, 0], [25, 0, 3, 0, 0, 0], [14, 1, 0, 0, 0, 0],
              [23, 1, 0, 0, 0, 0], [24, 0, 0, 0, 0, 0], [24, 1, 0, 0, 0, 0],
              [5, 2, 0, 0, 0, 0], [10, 3, 0, 2, 0, 0], [25, 0, 0, 0, 0, 0],
              [25, 0, 1, 0, 0, 0], [25, 1, 1, 0, 0, 0], [15, 3, 3, 2, 0, 0],
              [23, 2, 0, 0, 0, 0], [24, 0, 0, 0, 0, 0], [13, 0, 0, 0, 0, 0],
              [23, 3, 0, 0, 0, 0], [24, 0, 0, 0, 0, 0], [24, 1, 0, 0, 0, 0],
              [6, 2, 1, 0, 0, 0], [5, 3, 1, 0, 0, 0], [7, 4, 0, 3, 0, 0],
              [25, 0, 4, 0, 0, 0], [25, 0, 2, 0, 0, 0], [14, 1, 0, 0, 0, 0])
    return spin, jz, swap, call, clen, fact, deep, loop


def _mem(kind, size, index, value, free=False):
    rows = [[5, 1, size, 0, 0, 0], [16, 2, 1, kind, 0, 0]]
    if free:
        rows += [[17, 2, 0, 0, 0, 0]]
    rows += [[5, 3, index, 0, 0, 0], [5, 4, value, 0, 0, 0],
             [19, 2, 3, 4, 0, 0], [18, 5, 2, 3, 0, 0], [13, 5, 0, 0, 0, 0]]
    return _g(*rows)


def _grid(run, st, fails):
    points = [(a, b) for a in _SPAN for b in _SPAN]
    points.extend(_EXTRA)
    names = {6: "add", 7: "sub", 8: "mul", 9: "lt", 10: "eq", 20: "div", 21: "mod"}
    for op, name in names.items():
        try:
            rows = lower(_bin(op))
            if lower(_transform(_bin(op), 1, False, False)) != rows:
                _fail(fails, f"{name} layout")
        except Exception as exc:
            _fail(fails, f"{name}: {exc}")
            continue
        for a, b in points:
            xs = [a, b]
            try:
                got = run(rows, xs, st)
            except Exception as exc:
                _fail(fails, f"{name}({a},{b}): {exc}")
                continue
            y, rc = _arith(op, a, b)
            ok = got[0] == rc and _same(got[3], xs) and _same(got[2], st) and (rc != 0 or got[1] == y)
            if not ok:
                _fail(fails, f"{name}({a},{b}): {got[:4]!r}")


def _set_wrote(ns, st):
    if isinstance(st, int):
        return ns == 42
    if isinstance(ns, (list, tuple)) and ns and len(ns) == len(st) and ns[0] == 42:
        return list(ns[1:]) == list(st[1:])
    return ns == 42


def _independent(run, st, fails):
    spin, jz, swap, call, clen, fact, deep, loop = _graphs()
    _expect(run, _g([5, 1, _LO, 0, 0, 0], [13, 1, 0, 0, 0, 0]), [0], st,
            _value(_LO, st, [0]), fails, "imm-min")
    _expect(run, _g([5, 1, _HI, 0, 0, 0], [13, 1, 0, 0, 0, 0]), [0], st,
            _value(_HI, st, [0]), fails, "imm-max")
    _expect(run, jz, [0], st, _value(3, st, [0]), fails, "jz-zero")
    _expect(run, jz, [5], st, _value(4, st, [5]), fails, "jz-nonzero")
    _expect(run, swap, [0], st, _value(5, st, [0]), fails, "swap-cycle")
    _expect(run, call, [0], st, _value(42, st, [0]), fails, "call")
    _expect(run, clen, [8, 9, 10], st, _value(3, st, [8, 9, 10]), fails, "call-ref")
    _expect(run, fact, [0], st, _value(1, st, [0]), fails, "fact0")
    _expect(run, fact, [6], st, _value(720, st, [6]), fails, "fact6")
    _expect(run, deep, [4], st, _value(7, st, [4]), fails, "rec-base")
    _expect(run, deep, [40], st, _quiet(7, st, [40]), fails, "stack")
    _expect(run, spin, [0], st, _quiet(5, st, [0]), fails, "fuel")
    _expect(run, loop, [0], st, _value(0, st, [0]), fails, "loop0")
    _expect(run, loop, [4], st, _value(10, st, [4]), fails, "loop4")
    for kind, tag in ((1, "i32"), (2, "u8")):
        _expect(run, _mem(kind, 4, 0, 200), [0], st, _value(200, st, [0]), fails, tag + "-rt")
        _expect(run, _mem(kind, 4, 4, 1), [0], st, _quiet(4, st, [0]), fails, tag + "-hi")
        _expect(run, _mem(kind, 4, -1, 1), [0], st, _quiet(4, st, [0]), fails, tag + "-lo")
        _expect(run, _mem(kind, 1, 0, 1, True), [0], st, _quiet(2, st, [0]), fails, tag + "-stale")
        alen = _g([5, 1, 4, 0, 0, 0], [16, 2, 1, kind, 0, 0], [2, 3, 2, 0, 0, 0],
                  [13, 3, 0, 0, 0, 0])
        _expect(run, alen, [0], st, _value(4, st, [0]), fails, tag + "-len")
    _expect(run, _mem(1, 1, 0, 256), [0], st, _value(256, st, [0]), fails, "i32-256")
    _expect(run, _mem(1, 1, 0, -1), [0], st, _value(-1, st, [0]), fails, "i32-neg")
    for value in (0, 255):
        _expect(run, _mem(2, 1, 0, value), [0], st, _value(value, st, [0]), fails, f"u8-{value}")
    for value in (-1, 256):
        _expect(run, _mem(2, 1, 0, value), [0], st, _quiet(4, st, [0]), fails, f"u8-{value}")
    # Reassociation changes intermediate overflow even if integer algebra agrees.
    for left in (True,False):
        head = [[5,1,_HI,0,0,0],[5,2,1,0,0,0]]
        order = ([[6,3,1,2,0,0],[7,4,3,2,0,0]] if left else
                 [[7,3,2,2,0,0],[6,4,1,3,0,0]])
        expected = _quiet(6,st,[]) if left else _value(_HI,st,[])
        _expect(run,_g(*head,*order,[13,4,0,0,0,0]),[],st,expected,fails,"reassociation")
    xs = [1, 2]
    store = _g([5, 1, 0, 0, 0, 0], [5, 2, 99, 0, 0, 0], [19, 0, 1, 2, 0, 0],
               [5, 3, 7, 0, 0, 0], [13, 3, 0, 0, 0, 0])
    _expect(run, store, xs, st, lambda g: g[0] == 0 and g[1] == 7 and _same(g[3], [99, 2]),
            fails, "store-commit")
    rollback = _g([5, 1, 0, 0, 0, 0], [5, 2, 99, 0, 0, 0], [19, 0, 1, 2, 0, 0],
                  [5, 3, 1, 0, 0, 0], [5, 4, 0, 0, 0, 0], [20, 5, 3, 4, 0, 0],
                  [13, 5, 0, 0, 0, 0])
    _expect(run, rollback, xs, st, _quiet(9, st, xs), fails, "store-rollback")
    setok = _g([5, 1, 42, 0, 0, 0], [4, 1, 0, 0, 0, 0], [5, 2, 1, 0, 0, 0],
               [13, 2, 0, 0, 0, 0])
    _expect(run, setok, [0], st, lambda g: g[0] == 0 and g[1] == 1 and _set_wrote(g[2], st),
            fails, "state-commit")
    setbad = _g([5, 1, 42, 0, 0, 0], [4, 1, 0, 0, 0, 0], [5, 2, 1, 0, 0, 0],
                [5, 3, 0, 0, 0, 0], [20, 4, 2, 3, 0, 0], [13, 4, 0, 0, 0, 0])
    _expect(run, setbad, [0], st, _quiet(9, st, [0]), fails, "state-rollback")
    _grid(run, st, fails)


def _corpus(pairs, run, fails):
    n = 0
    if not isinstance(pairs, list):
        _fail(fails, "PAIRS is not a list")
        return 0
    for pair in pairs:
        if not isinstance(pair, dict) or "actions" not in pair:
            _fail(fails, "bad pair")
            continue
        pid = pair.get("id", "?")
        actions = pair["actions"]
        before = [list(map(int, row)) for row in actions]
        relabel(actions, 0)
        if [list(map(int, row)) for row in actions] != before:
            _fail(fails, f"{pid} mutated")
        if relabel(actions, 0) != relabel(actions, 0):
            _fail(fails, f"{pid} nondeterministic")
        cases = _cases(pair)
        try:
            rows = lower(actions)
        except Exception as exc:
            if cases:
                _fail(fails, f"{pid} lower: {exc}")
            continue
        for seed in (1, 2):
            try:
                if lower(_transform(actions, seed, False, False)) != rows:
                    _fail(fails, f"{pid} layout {seed}")
            except Exception as exc:
                _fail(fails, f"{pid} layout {seed}: {exc}")
        variants = [("base", rows)]
        for seed in (1, 2):
            try:
                variants.append((f"relabel{seed}", lower(relabel(actions, seed))))
            except Exception as exc:
                _fail(fails, f"{pid} relabel {seed}: {exc}")
        for case in cases:
            exp = list(case[2:6])
            for name, variant in variants:
                n += 1
                try:
                    got = run(variant, case[0], case[1])
                except Exception as exc:
                    _fail(fails, f"{pid} {name}: {exc}")
                    continue
                if not _same(got[:4], exp):
                    _fail(fails, f"{pid} {name}: {got[:4]!r} != {exp!r}")
    return n


def main(argv):
    if len(argv) != 3:
        print("usage: python -m experiments.native_modality_v19.verify PAIRS RESULT_JSON",
              file=sys.stderr)
        return 2
    out = Path(argv[2])
    fails = []
    checked = 0
    try:
        pairs = json.loads(Path(argv[1]).read_text())
        with tempfile.TemporaryDirectory() as work:
            run, _, _ = engines(Path(work))
            checked = _corpus(pairs, run, fails)
            _independent(run, _state0(pairs if isinstance(pairs, list) else []), fails)
    except Exception as exc:
        _fail(fails, f"fatal: {exc}")
    report = {"ok": not fails, "checked": checked, "failure_count": len(fails),
              "failures": fails[:32]}
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("ok" if report["ok"] else f"FAIL {len(fails)}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
