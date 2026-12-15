import copy
import json
from reflex.graph import lower, _ROLES
from ..native_modality_v19.live import number
from ..native_modality_v20.corpus import topology
from ..native_modality_v19.bench import canonical

_TOPO = {22, 23, 24, 13, 14, 15}
_STATE = {3, 4}
_CONST = {5}
_EDGE = {25}
_FIELDS = ("topology", "control", "opcode", "producer", "edge", "constants", "state", "bindings", "operations")
_SITES = ("topology", "control", "opcode", "producer", "edge", "constants", "state", "except_bindings", "except_operations")

def _roles(op):
    try:
        if isinstance(op, int) and 0 <= op < len(_ROLES):
            return _ROLES[op] or ""
    except Exception:
        pass
    return ""

def _rows(actions):
    if not isinstance(actions, (list, tuple)):
        return []
    out = []
    for row in actions:
        out.append(list(row) if isinstance(row, (list, tuple)) else [row])
    return out

def _six(row):
    r = list(row[:6]) if isinstance(row, (list, tuple)) else [0]
    r.extend([0] * (6 - len(r)))
    return r[:6]

def _word(row, i):
    try:
        return row[i]
    except Exception:
        return None

def _positions(kind, grow):
    g = _six(grow)
    op, roles = g[0], _roles(g[0])
    if kind in ("opcode", "operations"):
        return [0]
    if kind == "topology":
        return list(range(6)) if op in _TOPO else []
    if kind == "state":
        return list(range(6)) if op in _STATE else []
    if kind == "constants":
        if op in _CONST:
            return [2]
        return [i + 1 for i, ch in enumerate(roles) if ch == "I"]
    if kind == "control":
        return [i + 1 for i, ch in enumerate(roles) if ch in "LF"]
    if kind == "producer":
        return [i + 1 for i, ch in enumerate(roles) if ch in "VSR"]
    if kind == "edge":
        if op in _EDGE:
            return list(range(6))
        return [i + 1 for i, ch in enumerate(roles) if ch == "E"]
    if kind == "bindings":
        return [i + 1 for i, ch in enumerate(roles) if ch in "VSR"]
    if kind == "except_bindings":
        skip = {i + 1 for i, ch in enumerate(roles) if ch in "VSR"}
        return [i for i in range(6) if i not in skip]
    if kind == "except_operations":
        return [1, 2, 3, 4, 5]
    return []

def _norm(actions):
    try:
        return _rows(number(copy.deepcopy(actions))[0]), True
    except Exception:
        return None, False

def _same(a, b):
    if a == b:
        return True
    try:
        return list(a) == list(b)
    except Exception:
        return False

def _case_ok(vm, code, case):
    try:
        xs, s, y, st = case
        snap = copy.deepcopy(xs)
        s_in = copy.deepcopy(s) if not isinstance(s, (int, float, str, bool, type(None))) else s
        got = vm(code, copy.deepcopy(xs), s_in)
        rc, y_out, st_out, after, steps = got
        if steps is None or steps > 50000 or not _same(after, snap):
            return False
        if y is None:
            return rc == 6 and y_out == 0 and st_out == s and _same(after, snap)
        return rc == 0 and y_out == y and st_out == st and _same(after, snap)
    except Exception:
        return False

def _run(vm, actions, cases):
    total = len(cases)
    if not isinstance(actions, list) or len(actions) > 96:
        return "invalid", {"ok": False, "passed": 0, "total": total, "lower": False}
    try:
        code = lower(copy.deepcopy(actions))
    except Exception:
        return "invalid", {"ok": False, "passed": 0, "total": total, "lower": False}
    passed = sum(1 for c in cases if _case_ok(vm, code, c))
    ok = passed == total
    return ("none" if ok else "behavior"), {"ok": ok, "passed": passed, "total": total, "lower": True}

def _apply(pred, ref, kind):
    pred, ref = _rows(pred), _rows(ref)
    hybrid = [list(r) for r in pred]
    for i in range(min(len(hybrid), len(ref))):
        g = _six(ref[i])
        p = _six(hybrid[i])
        for pos in _positions(kind, g):
            p[pos] = g[pos]
        hybrid[i] = p
    return hybrid

def _aligned(pred, ref):
    counts = {k: {"match": 0, "total": 0} for k in _FIELDS}
    n = min(len(pred), len(ref))
    for i in range(n):
        g = _six(ref[i])
        for kind in _FIELDS:
            for pos in _positions(kind, g):
                counts[kind]["total"] += 1
                if _word(pred[i], pos) == g[pos]:
                    counts[kind]["match"] += 1
    return counts

def _diverge(vm, pred, gold, cases):
    pred, gold = _rows(pred), _rows(gold)
    found = {"index": None, "kind": "none", "causal": "not_minimal", "first_behavior": None}
    for k in range(0, len(pred) + 1):
        hybrid = [list(r) for r in pred[:k]] + [list(r) for r in gold[k:]]
        kind, rec = _run(vm, hybrid, cases)
        if not rec["ok"] and found["index"] is None:
            found["index"] = k
            found["kind"] = "invalid" if kind == "invalid" else "behavior"
        if kind=="behavior":
            found["first_behavior"]=k
            return found
    if len(pred)<len(gold):
        kind,record=_run(vm,pred,cases)
        if kind=='behavior':
            found['first_behavior']=len(pred)
        if not record['ok'] and found['index'] is None:
            found.update(index=len(pred),kind='short_'+kind)
    return found

def analyze(vm, tasks, predictions):
    out = {}
    if set(predictions)!=set(t["id"] for t in tasks):
        raise ValueError("coverage")
    for task in tasks or []:
        tid = task.get("id")
        gold_raw = task.get("actions")
        ref, _ = _norm(gold_raw)
        if ref is None:
            ref = _rows(gold_raw)
        pred_pack = predictions.get(tid, {}) or {}
        raw = pred_pack.get("actions")
        base, norm_ok = _norm(raw)
        if base is None:
            base = _rows(raw) if isinstance(raw, (list, tuple)) else []
        public = list(task.get("public") or [])
        hidden = list(task.get("hidden") or [])
        sites = {"raw": raw if isinstance(raw, list) else _rows(raw)}
        sites["witness"] = [list(r) for r in ref]
        for name in _SITES:
            sites[name] = _apply(base, ref, name)
        def pack(cases):
            block = {}
            for name, acts in sites.items():
                kind, rec = _run(vm, acts if isinstance(acts, list) else _rows(acts), cases)
                if name!="witness" and not pred_pack.get("stopped",False):
                    rec["ok"]=False
                    kind="incomplete"
                rec["kind"] = kind
                block[name] = rec
            return block
        raw_kind, raw_rec = _run(vm, sites["raw"] if isinstance(sites["raw"], list) else [], public + hidden)
        out[tid] = {
            "validity": bool(pred_pack.get("stopped",False) and norm_ok and raw_rec["lower"] and isinstance(raw, list) and len(raw) <= 96),
            "normalized": norm_ok,
            "stopped": bool(pred_pack.get("stopped", False)),
            "cohort": task.get("cohort"),
            "family": task.get("family"),
            "public": pack(public),
            "hidden": pack(hidden),
            "aligned_free_rows": _aligned(base, ref),
            "divergence": _diverge(vm, base, ref, public + hidden),
        }
        out[tid]["divergence"]["raw_kind"] = raw_kind
    return out

def _key(obj):
    try:
        return json.dumps(obj, sort_keys=True, default=str)
    except Exception:
        return str(obj)

def _freeze(actions):
    try:
        return tuple(tuple(r) for r in _rows(actions))
    except Exception:
        return None

def _dep_key(actions):
    return canonical(actions)

def _topo_key(actions):
    return topology(actions)

def _strings(row, task=False):
    words=list(row.get("words", []))
    if row.get("request"):
        words.append(row["request"])
    return [" ".join(s.lower().split()) for s in words]

def _add(index, key, tid):
    if key is not None:
        index.setdefault(key, set()).add(tid)

def audit(training, tasks):
    exact, norm, dep, topo, fam, strings = {}, {}, {}, {}, {}, {}
    for row in training or []:
        tid = row.get("id")
        acts = row.get("actions")
        _add(exact, _freeze(acts), tid)
        rows, ok = _norm(acts)
        _add(norm, _freeze(rows) if ok else None, tid)
        _add(dep, _dep_key(acts), tid)
        _add(topo, _topo_key(acts), tid)
        _add(fam, row.get("family"), tid)
        for s in _strings(row):
            _add(strings, s, tid)
    out = {}
    for task in tasks or []:
        tid = task.get("id")
        acts = task.get("actions")
        rows, ok = _norm(acts)
        def hit(index, key):
            return bool(key is not None and index.get(key))
        out[tid] = {
            "exact": hit(exact, _freeze(acts)),
            "normalized": hit(norm, _freeze(rows) if ok else None),
            "dependency": hit(dep, _dep_key(acts)),
            "control_topology": hit(topo, _topo_key(acts)),
            "family": hit(fam, task.get("family")),
            "strings": any(hit(strings, s) for s in _strings(task, task=True)),
        }
    return out
