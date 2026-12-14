"""Deterministic label-free single edits for reflex symbolic graphs."""
import json, sys, tempfile
from pathlib import Path
from reflex.graph import edit, lower

_ROLES = ("", "D", "DR", "D", "S", "DI", "DSS", "DSS", "DSS", "DSS", "DSS", "DV", "DFV", "S", "L", "SLL", "DSK", "R", "DRS", "RSS", "DSS", "DSS", "FK", "L", "DK", "EV")
_KIND = {"V": (0, 1, 2), "S": (0,), "R": (1, 2)}
CATS = ("wrong_source", "loop_carry", "comparison", "state_update", "branch", "off_by_one", "signed_overflow", "ordering", "call_argument", "early_termination")
_CAP, _PER, _I32 = 384, 64, 1 << 31

def invert(actions, cmd):
    """Inverse of one edit. Applying it to edit(actions, cmd) restores actions."""
    op, index, col = int(cmd[0]), int(cmd[1]), int(cmd[2])
    if op == 26:
        return [28, index, 0]
    if op == 28:
        return [26, index, 0, *[int(x) for x in actions[index]]]
    if op == 27:
        return [27, index, 0, *[int(x) for x in actions[index]]]
    if op == 29:
        return [29, index, col, int(actions[index][col])]
    raise ValueError("edit")

def edits(actions):
    """Yield <=384 (category, command) edits. Round-robin; each one lower()s and changes code."""
    rows = _as_rows(actions)
    if not rows:
        return
    buckets = _collect(rows)
    try:
        base = lower(rows)
    except ValueError:
        base = None
    pos, seen, made = [0] * len(CATS), set(), 0
    while made < _CAP:
        moved = False
        for i, cat in enumerate(CATS):
            while pos[i] < len(buckets[cat]):
                cmd = buckets[cat][pos[i]]
                pos[i] += 1
                key = tuple(cmd)
                if key in seen:
                    continue
                seen.add(key)
                if _changed(rows, cmd, base):
                    yield cat, list(cmd)
                    made += 1
                    moved = True
                    break
            if made >= _CAP:
                break
        if not moved:
            break

def _as_rows(actions):
    if not isinstance(actions, (list, tuple)) or len(actions) > 512:
        return None
    out = []
    for row in actions:
        if not isinstance(row, (list, tuple)) or len(row) != 6 or any(type(x) is not int or x < -_I32 or x >= _I32 for x in row):
            return None
        out.append(list(row))
    return out

def _changed(actions, cmd, base):
    try:
        got = lower(edit(actions, cmd))
    except ValueError:
        return False
    return base is None or got != base

def _analyze(actions):
    funcs, blocks, prior, owner = {}, {}, [None] * len(actions), [None] * len(actions)
    cur = blk = None
    defs = {}
    for i, row in enumerate(actions):
        op = row[0]
        if op == 22:
            cur, blk, defs = row[1], None, {}
            funcs[cur] = row[2]
        elif op == 23 and cur is not None:
            blk = {"func": cur, "label": row[1], "start": i, "params": [], "rows": [], "term": None}
            blocks[(cur, row[1])] = blk
            defs = {}
        elif blk is not None and 1 <= op <= 25:
            prior[i], owner[i] = dict(defs), blk
            blk["rows"].append(i)
            if op == 24:
                defs[row[1]] = row[2]
                blk["params"].append((row[1], row[2]))
            elif op in (13, 14, 15):
                blk["term"] = i
            elif _ROLES[op][:1] == "D":
                kind = 1 if op == 1 else defs.get(row[2], 0) if op == 11 else row[3] if op == 16 else 0
                defs[row[1]] = kind
    return funcs, blocks, prior, owner

def _alts(defs, role, cur, same=False):
    if not defs or cur not in defs:
        return []
    allow = (defs[cur],) if same else _KIND[role]
    return sorted(h for h, k in defs.items() if k in allow and h != cur)

def _psig(blk):
    return tuple(k for _, k in blk["params"])

def _ekinds(actions, blk, edge, prior):
    kinds = []
    for i in blk["rows"]:
        row = actions[i]
        if row[0] == 25 and row[1] == edge:
            if prior[i] is None or row[2] not in prior[i]:
                return None
            kinds.append(prior[i][row[2]])
    return tuple(kinds)

def _backs(actions, blocks, blk):
    term = blk["term"]
    if term is None:
        return set()
    row = actions[term]
    if row[0] == 14:
        pairs = ((0, row[1]),)
    elif row[0] == 15:
        pairs = ((0, row[2]), (1, row[3]))
    else:
        return set()
    out = set()
    for edge, lab in pairs:
        dst = blocks.get((blk["func"], lab))
        if dst is not None and dst["start"] < term:
            out.add(edge)
    return out

def _spread(items, salt):
    uniq, seen = [], set()
    for _r, cmd in sorted(items, key=lambda it: (it[0], tuple(it[1]))):
        if tuple(cmd) not in seen:
            seen.add(tuple(cmd))
            uniq.append(cmd)
    n = len(uniq)
    if not n:
        return []
    step, j = n // 3 + 1, (n // 2 + salt * (n // 6 + 1)) % n
    out, used, guard = [], set(), 0
    while len(out) < min(_PER, n) and guard < n * 4:
        if j not in used:
            used.add(j)
            out.append(uniq[j])
        j = (j + step) % n
        guard += 1
        if guard == n and len(out) < min(_PER, n):
            step = 1
    return out

def _retarget(add, actions, blocks, prior, blk, i, row):
    func = blk["func"]
    slots = ((1, 0, row[1]),) if row[0] == 14 else ((2, 0, row[2]), (3, 1, row[3]))
    if row[0] == 15 and row[2] != row[3]:
        b0, b1 = blocks.get((func, row[2])), blocks.get((func, row[3]))
        k0, k1 = _ekinds(actions, blk, 0, prior), _ekinds(actions, blk, 1, prior)
        if b0 and b1 and _psig(b0) == _psig(b1) and k0 == _psig(b0) and k1 == _psig(b0):
            add("branch", i, [27, i, 0, 15, row[1], row[3], row[2], row[4], row[5]])
    for col, edge, lab in slots:
        kinds = _ekinds(actions, blk, edge, prior)
        if kinds is None:
            continue
        for (_f, other), dst in sorted(blocks.items()):
            if _f != func or other == lab or _psig(dst) != kinds:
                continue
            pure = [actions[j][0] for j in dst["rows"] if actions[j][0] != 24] == [13]
            cat = "early_termination" if pure else "off_by_one" if abs(other - lab) == 1 else "branch"
            add(cat, i, [29, i, col, other])
    if row[0] != 13 and not any(actions[j][0] == 25 for j in blk["rows"]):
        scalars = [h for h, k in (prior[i] or {}).items() if k == 0]
        if scalars:
            add("early_termination", i, [27, i, 0, 13, scalars[0], 0, 0, 0, 0])

def _state(add, actions, prior, blk):
    at = next((i for i in blk["rows"] if actions[i][0] == 25), blk["term"])
    if at is None or prior[at] is None:
        return
    scalars = sorted(h for h, k in prior[at].items() if k == 0)
    refs = sorted(h for h, k in prior[at].items() if k in (1, 2))
    picks = []
    if scalars:
        picks.append(scalars[0])
    if len(scalars) > 1:
        picks.append(scalars[-1])
    for handle in picks:
        add("state_update", at, [26, at, 0, 4, handle, 0, 0, 0, 0])
    if refs and scalars:
        add("state_update", at, [26, at, 0, 19, refs[0], scalars[0], scalars[-1], 0, 0])
    params = {h for h, _k in blk["params"]}
    body = [i for i in blk["rows"] if actions[i][0] != 24]
    for i in body[1:]:
        row = actions[i]
        if (row[0] == 4 and row[1] in params) or (row[0] == 19 and all(x in params for x in row[1:4])):
            add("ordering", body[0], [26, body[0], 0, *row])

def _collect(actions):
    funcs, blocks, prior, owner = _analyze(actions)
    raw = {c: [] for c in CATS}
    def add(cat, row, cmd):
        raw[cat].append((row, cmd))
    for i, row in enumerate(actions):
        op, blk, defs = row[0], owner[i], prior[i]
        if blk is None or defs is None:
            continue
        if op == 25:
            pool = _alts(defs, "V", row[2], True)
            back = row[1] in _backs(actions, blocks, blk)
            if back:
                prefs = [h for h, _k in blk["params"] if h in pool]
                pool = prefs + [h for h in pool if h not in prefs]
            for alt in pool[:3]:
                add("loop_carry" if back else "call_argument", i, [29, i, 2, alt])
            continue
        if op == 12:
            for alt in _alts(defs, "V", row[3], True)[:3]:
                add("call_argument", i, [29, i, 3, alt])
            kind = defs.get(row[3])
            for handle, fk in sorted(funcs.items()):
                if handle != row[2] and fk == kind:
                    add("call_argument", i, [29, i, 2, handle])
            for lit in (0, 1, -1):
                add("early_termination", i, [27, i, 0, 5, row[1], lit, 0, 0, 0])
            if kind == 0:
                add("early_termination", i, [27, i, 0, 11, row[1], row[3], 0, 0, 0])
            continue
        if op == 15:
            for alt in _alts(defs, "S", row[1])[:3]:
                add("comparison", i, [29, i, 1, alt])
        if op in (9, 10):
            add("comparison", i, [27, i, 0, 19 - op, row[1], row[2], row[3], row[4], row[5]])
        if op == 5:
            lit = row[2]
            for nxt in (lit + 1, lit - 1):
                if -_I32 <= nxt < _I32:
                    add("off_by_one", i, [29, i, 2, nxt])
            neg = None if lit == -_I32 else -lit
            for nxt in (neg, 0, 1, -1, _I32 - 1, -_I32):
                if nxt is not None and nxt != lit and -_I32 <= nxt < _I32:
                    add("signed_overflow", i, [29, i, 2, nxt])
        if 6 <= op <= 8:
            add("signed_overflow", i, [27, i, 0, 6 + (op - 5) % 3, row[1], row[2], row[3], row[4], row[5]])
        if op in (6, 7, 8, 9, 10, 20, 21) and row[2] != row[3]:
            add("ordering", i, [27, i, 0, op, row[1], row[3], row[2], row[4], row[5]])
        if op == 19 and row[2] != row[3]:
            add("ordering", i, [27, i, 0, 19, row[1], row[3], row[2], row[4], row[5]])
        if op in (4, 19):
            add("state_update", i, [28, i, 0])
        for col, role in enumerate(_ROLES[op], 1):
            if role in _KIND and op not in (12, 15, 25):
                for alt in _alts(defs, role, row[col], role == "V")[:2]:
                    add("wrong_source", i, [29, i, col, alt])
        if op in (14, 15):
            _retarget(add, actions, blocks, prior, blk, i, row)
    for blk in blocks.values():
        _state(add, actions, prior, blk)
    return {cat: _spread(raw[cat], n) for n, cat in enumerate(CATS)}

def _norm(v):
    return [_norm(x) for x in v] if isinstance(v, (list, tuple)) else v

def _run(run, rows, xs, state):
    return run(rows, xs, state)

def _same(got, case):
    got_v = [got[0], _norm(got[1]), _norm(got[2]), _norm(got[3])]
    exp = [case[2], _norm(case[3]), _norm(case[4]), _norm(case[5])]
    return got_v == exp

def _note(agg, seen, pid, cat, cmd, ci, case, got, err):
    if len(agg["witnesses"]) >= 8 or (pid, cat) in seen:
        return
    seen.add((pid, cat))
    item = {"id": pid, "category": cat, "cmd": list(cmd), "case": ci, "expected": [case[2], case[3]]}
    if err:
        item["got"] = None
        item["error"] = err
    else:
        item["got"] = [got[0], got[1], _norm(got[2]) == _norm(case[4]), _norm(got[3]) == _norm(case[5])]
    agg["witnesses"].append(item)

def _try(run, rows, case):
    try:
        return _same(_run(run, rows, case[0], case[1]), case)
    except Exception:
        return False

def _scan(run, rows, cases):
    for ci, case in enumerate(cases):
        try:
            got = _run(run, rows, case[0], case[1])
        except Exception as exc:
            return ("x", ci, None, type(exc).__name__)
        if not _same(got, case):
            return ("c", ci, got, None)
    return None

def _verify(pairs, run):
    z = {"edits": 0, "rejected": 0, "preserved": 0, "changed": 0}
    agg = {"train_pairs": 0, "skipped_pairs": 0, "edits": 0, "rejected": 0, "preserved": 0,
           "changed": 0, "exec_errors": 0, "no_cases": 0, "baseline_mismatch": 0,
           "by_category": {c: dict(z) for c in CATS}, "witnesses": []}
    seen = set()
    for nth, pair in enumerate(pairs or []):
        if not isinstance(pair, dict) or pair.get("split") != "train":
            agg["skipped_pairs"] += 1
            continue
        agg["train_pairs"] += 1
        actions, pid = pair.get("actions") or [], pair.get("id", nth)
        cases = [c for key in ("public", "hidden") for c in (pair.get(key) or [])
                 if isinstance(c, (list, tuple)) and len(c) >= 6]
        try:
            base = lower(actions)
            if cases and not all(_try(run, base, c) for c in cases):
                agg["baseline_mismatch"] += 1
        except ValueError:
            agg["baseline_mismatch"] += 1
        for cat, cmd in edits(actions):
            b = agg["by_category"][cat]
            agg["edits"] += 1
            b["edits"] += 1
            try:
                changed = edit(actions, cmd)
                assert edit(changed, invert(actions, cmd)) == actions
                lowered = lower(changed)
            except ValueError:
                agg["rejected"] += 1
                b["rejected"] += 1
                continue
            if not cases:
                agg["no_cases"] += 1
                continue
            bad = _scan(run, lowered, cases)
            if bad is None:
                agg["preserved"] += 1
                b["preserved"] += 1
                continue
            kind, ci, got, err = bad
            if kind == "x":
                agg["exec_errors"] += 1
            else:
                agg["changed"] += 1
                b["changed"] += 1
            _note(agg, seen, pid, cat, cmd, ci, cases[ci], got, err)
    return agg

def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    if len(argv) != 3:
        print("usage: python3 -m experiments.native_modality_v19.mutations PAIRS OUT_JSON", file=sys.stderr)
        return 2
    payload = json.loads(Path(argv[1]).read_text())
    pairs = payload.get("pairs", payload.get("data", [])) if isinstance(payload, dict) else payload
    from experiments.native_modality_v17.corpus.build import engines
    with tempfile.TemporaryDirectory() as work:
        run, _, _ = engines(Path(work))
        summary = _verify(pairs, run)
    dest = Path(argv[2])
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, separators=(",", ":")))
    keys = ("train_pairs", "edits", "rejected", "preserved", "changed", "exec_errors")
    print(json.dumps({k: summary[k] for k in keys}, separators=(",", ":")))
    return int(not summary["train_pairs"] or any(summary[k] for k in ("baseline_mismatch","no_cases","exec_errors","rejected")))

if __name__ == "__main__":
    raise SystemExit(main())
