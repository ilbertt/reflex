"""Public selection and sealed evaluation. No model source is executed."""
from reflex.graph import lower
from ..native_modality_v19.bench import canonical
from ..native_modality_v20.corpus import topology
from ..native_modality_v20.text_judge import check

_CAP, _ACT = 64, 96


def _rows(rows):
    if not isinstance(rows, list):
        return []
    return [r for r in rows if isinstance(r, dict) and type(r.get("id")) is str]


def _public(row):
    raw = row.get("public")
    if not isinstance(raw, list) or len(raw) != 6:
        return None
    out = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 4:
            return None
        out.append(tuple(item))
    return out


def _sealed(row):
    cases=row.get("hidden")
    if not isinstance(cases,list) or not cases or not all(isinstance(c,list) and len(c)==4 for c in cases):
        raise ValueError("sealed case coverage")
    return cases


def _expect(got, case):
    xs, state, y, st = case
    if not isinstance(got, tuple) or len(got) < 5:
        return False, "vm"
    rc, y_out, st_out, after = got[:4]
    try:
        unchanged = list(after) == list(xs)
    except Exception:
        return False, "input"
    if not unchanged:
        return False, "input"
    if y is None:
        return (rc == 6 and y_out == 0 and st_out == state), "overflow"
    if type(y) is not int or rc == 6:
        return False, "overflow" if rc == 6 else "type"
    ok=rc == 0 and y_out == y and st_out == st
    return ok, "ok" if ok else "mismatch"


def _numeric(vm, actions, cases):
    if type(actions) is not list or not 0 < len(actions) <= _ACT:
        return False, "malformed", 0, 0
    try:
        code = lower(actions)
    except ValueError:
        return False, "lower", 0, 0
    calls = steps = 0
    for case in cases:
        got = vm(code, case[0], case[1])
        calls += 1
        if isinstance(got, tuple) and len(got) >= 5 and type(got[4]) is int:
            steps += got[4]
        ok, status = _expect(got, case)
        if not ok:
            return False, status, calls, steps
    return True, "ok", calls, steps


def _textual(text, cases):
    if type(text) is not str or not text or len(text) > 4096:
        return False, "malformed", 0, 0
    try:
        result = check(text, [list(c) for c in cases])
    except Exception:
        return False, "text", 1, 0
    if isinstance(result, tuple) and len(result) >= 2 and result[1] == "correct" and result[0] == len(cases):
        return True, "correct", len(cases), 0
    status = result[1] if isinstance(result, tuple) and len(result) >= 2 else "text"
    return False, str(status), min(len(cases),result[0]+1), 0


def _one(vm, cand, cases):
    if type(cand) is not dict or ("actions" in cand) == ("text" in cand):
        return False, "malformed", 0, 0
    if "actions" in cand:
        if cand.get("stopped", True) is not True:
            return False, "incomplete", 0, 0
        return _numeric(vm, cand.get("actions"), cases)
    return _textual(cand.get("text"), cases)


def _cands(predictions, ident):
    raw = predictions.get(ident, []) if type(predictions) is dict else []
    return raw[:_CAP] if type(raw) is list else []


def select(vm, public_rows, predictions):
    out = {}
    ids=[r["id"] for r in _rows(public_rows)]
    if len(set(ids))!=len(public_rows) or set(ids)!=set(predictions):
        raise ValueError("panel coverage")
    if any(not isinstance(v,list) or len(v)>_CAP for v in predictions.values()):
        raise ValueError("invalid candidate budget")
    for row in _rows(public_rows):
        ident, cases, cands = row["id"], _public(row), _cands(predictions, row["id"])
        if cases is None:
            out[ident] = {"selected": None, "statuses": ["coverage"] * len(cands), "calls": 0, "steps": 0}
            continue
        statuses, calls, steps, selected = [], 0, 0, None
        for i, cand in enumerate(cands):
            ok, status, n, k = _one(vm, cand, cases)
            statuses.append(status)
            calls += n
            steps += k
            if ok and selected is None:
                selected = i
        out[ident] = {"selected": selected, "statuses": statuses, "calls": calls, "steps": steps}
    return out


def score(vm, private_rows, predictions, decisions):
    fresh = select(vm, private_rows, predictions)
    decisions = decisions if type(decisions) is dict else {}
    out = {}
    for row in _rows(private_rows):
        ident, cands = row["id"], _cands(predictions, row["id"])
        sealed = _sealed(row)
        statuses, passed = [], []
        for i, cand in enumerate(cands):
            ok, status, _, _ = _one(vm, cand, sealed) if sealed else (False, "coverage", 0, 0)
            statuses.append(status)
            if ok and fresh[ident]["statuses"][i] in ("ok","correct"):
                passed.append(i)
        selected = fresh.get(ident, {}).get("selected")
        claimed = decisions.get(ident)
        claimed_sel = claimed.get("selected") if isinstance(claimed, dict) else None
        if claimed_sel != selected or claimed != fresh[ident]:
            correct, wrong, abstain, failure = False, True, False, "public-recheck"
        elif selected is None:
            correct, wrong, abstain, failure = False, False, True, None
        elif selected in passed:
            correct, wrong, abstain, failure = True, False, False, None
        else:
            correct, wrong, abstain, failure = False, True, False, statuses[selected]
        out[ident] = {
            "first": 0 in passed, "correct": correct, "wrong": wrong, "abstain": abstain,
            "any": bool(passed), "passed": passed, "failure": failure,
        }
    return out


def _norm(text):
    return " ".join(text.lower().split()) if type(text) is str else ""


def _sig(fn, value):
    try:
        return fn(value)
    except Exception:
        return None


def audit(training, private_rows):
    keys = ("exact", "canonical", "topology", "family", "wording")
    hits = {k: [] for k in keys}
    graphs, cans, tops, fams, words = [], [], [], set(), []
    for item in training if isinstance(training, list) else []:
        if not isinstance(item, dict):
            continue
        graphs.append(item.get("actions"))
        cans.append(_sig(canonical, item.get("actions")))
        tops.append(_sig(topology, item.get("actions")))
        if type(item.get("family")) is str:
            fams.add(item["family"])
        words.append(_norm(item.get("request")))
    for row in _rows(private_rows):
        ident, acts = row["id"], row.get("actions")
        if acts is not None and any(acts == g for g in graphs if g is not None):
            hits["exact"].append(ident)
        can, top = _sig(canonical, acts), _sig(topology, acts)
        if can is not None and any(can == c for c in cans if c is not None):
            hits["canonical"].append(ident)
        if top is not None and any(top == t for t in tops if t is not None):
            hits["topology"].append(ident)
        if type(row.get("family")) is str and row["family"] in fams:
            hits["family"].append(ident)
        bag = {_norm(row.get("request")), _norm(row.get("paraphrase"))} - {""}
        if bag and any(w in bag for w in words if w):
            hits["wording"].append(ident)
    hits["clean"] = not any(hits[k] for k in keys)
    return hits
