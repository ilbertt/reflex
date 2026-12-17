"""Structural oracle for the v26 panel. Stdlib only. No guest or model import."""

import copy

_I32 = (-2147483648, 2147483647)
_KINDS = {"int", "text"}
_FORMS = {"add": 2, "sub": 2, "mul": 2, "neg": 1, "abs": 1}
_STATUS = {"ready", "running", "suspended", "done", "failed"}
_OPS = {"dispatch", "suspend", "resume", "cancel", "notify", "wait"}
_CALC = {"A17": ("add", -40, 15), "A23": ("mul", -12, -3)}
_RULES = {
    "B01a": "dispatch_wait", "B01b": "notify",
    "B02a": "dispatch_wait", "B02b": "dispatch_wait",
    "B03a": "notify", "B03b": "dispatch_noop",
    "B04a": "resume_armed", "B04b": "resume_armed",
    "B05a": "cancel_failed", "B05b": "notify_failed",
    "B06a": "dispatch_fallback_wait", "B06b": "dispatch_fallback_wait",
    "B07a": "dispatch_wait", "B07b": "dispatch_wait",
    "B08a": "resume_then_dispatch", "B08b": "resume_then_dispatch",
    "B09a": "suspend_busy", "B09b": "suspend_busy",
    "B10a": "cancel_then_dispatch", "B10b": "cancel_then_dispatch",
    "B11a": "notify_done_wait", "B11b": "notify_done_wait",
    "B12a": "notify_done_wait", "B12b": "notify_done_wait",
    "B13a": "dispatch_wait", "B13b": "suspend_running",
    "B14a": "dispatch_pref_noop", "B14b": "dispatch_pref_noop",
    "B15a": "busy_wait_suspend", "B15b": "dispatch_ignore_busy",
    "B16a": "dispatch_low_cancel", "B16b": "notify",
}


def grade(case, observed):
    try:
        kind = case["id"][0]
        if kind == "A":
            return _grade_a(case, observed)
        if kind == "B":
            return _grade_b(case, observed)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        return False
    return False


def _is_int(value):
    return type(value) is int and _I32[0] <= value <= _I32[1]


def _ascii16(value, empty_ok):
    if type(value) is not str or len(value) > 16:
        return False
    if not empty_ok and not value:
        return False
    return all(32 <= ord(ch) < 127 for ch in value)


def _name(value):
    return _ascii16(value, False) and value[0].isalpha() and all(ch.isalnum() or ch == "_" for ch in value)


def _keys(obj, allowed):
    return type(obj) is dict and set(obj) == set(allowed)


def _grade_a(case, observed):
    expect = case["expected"]
    if not _same(observed, expect):
        return False
    if not _keys(observed, ("fields", "rows", "fns", "answers")):
        return False
    fields = observed["fields"]
    if type(fields) is not list or len(fields) not in (0, 6):
        return False
    names = []
    for field in fields:
        if not _keys(field, ("name", "kind")) or not _name(field["name"]) or field["kind"] not in _KINDS:
            return False
        names.append(field["name"])
    if len(set(names)) != len(names):
        return False
    rows = observed["rows"]
    if type(rows) is not list:
        return False
    for row in rows:
        if type(row) is not list or len(row) != len(fields):
            return False
        for cell, field in zip(row, fields):
            if field["kind"] == "int" and not _is_int(cell):
                return False
            if field["kind"] == "text" and not _ascii16(cell, True):
                return False
    fns = observed["fns"]
    if type(fns) is not list or len(fns) > 4:
        return False
    seen = set()
    for fn in fns:
        if not _keys(fn, ("name", "form", "args")) or not _name(fn["name"]):
            return False
        if fn["form"] not in _FORMS or type(fn["args"]) is not list or len(fn["args"]) != _FORMS[fn["form"]]:
            return False
        if any(type(arg) is not str or arg not in names for arg in fn["args"]):
            return False
        seen.add(fn["name"])
    if len(seen) != len(fns):
        return False
    return _answers_ok(case["id"], observed)


def _answers_ok(cid, observed):
    answers = observed["answers"]
    if type(answers) is not list:
        return False
    last = {}
    for answer in answers:
        tag = answer.get("tag") if type(answer) is dict else None
        if tag == "cell":
            if not _keys(answer, ("tag", "row", "field", "value")):
                return False
            row, field = answer["row"], answer["field"]
            if not _is_int(row) or row < 0 or row >= len(observed["rows"]):
                return False
            if field not in [item["name"] for item in observed["fields"]]:
                return False
            idx = [item["name"] for item in observed["fields"]].index(field)
            if not _same(observed["rows"][row][idx], answer["value"]):
                return False
        elif tag == "fn":
            if not _keys(answer, ("tag", "name", "row", "value")) or not _is_int(answer["value"]):
                return False
            last[(answer["name"], answer["row"])] = answer["value"]
        elif tag == "count":
            if not _keys(answer, ("tag", "of", "value")) or answer["of"] not in ("fields", "rows"):
                return False
            want = len(observed["fields"] if answer["of"] == "fields" else observed["rows"])
            if answer["value"] != want or type(answer["value"]) is not int:
                return False
        elif tag == "kind":
            if not _keys(answer, ("tag", "field", "value")):
                return False
            kinds = {item["name"]: item["kind"] for item in observed["fields"]}
            if kinds.get(answer["field"]) != answer["value"]:
                return False
        elif tag == "absent":
            if not _keys(answer, ("tag", "row")) or not _is_int(answer["row"]):
                return False
            if 0 <= answer["row"] < len(observed["rows"]):
                return False
        elif tag == "refused":
            if not _keys(answer, ("tag", "name")) or answer["name"] in {fn["name"] for fn in observed["fns"]}:
                return False
            if len(observed["fns"]) != 4:
                return False
        elif tag == "calc":
            if not _keys(answer, ("tag", "value")) or answer["value"] != _apply(*_CALC[cid]):
                return False
        else:
            return False
    by_name = {fn["name"]: fn for fn in observed["fns"]}
    for (name, row), value in last.items():
        if name not in by_name or not _is_int(row) or row < 0 or row >= len(observed["rows"]):
            return False
        if _eval_fn(by_name[name], observed["rows"][row], observed["fields"]) != value:
            return False
    return True


def _apply(form, left, right):
    if form == "add":
        return left + right
    if form == "mul":
        return left * right
    raise ValueError(form)


def _eval_fn(fn, row, fields):
    idx = {field["name"]: i for i, field in enumerate(fields)}
    vals = [row[idx[arg]] for arg in fn["args"]]
    if fn["form"] == "add":
        return vals[0] + vals[1]
    if fn["form"] == "sub":
        return vals[0] - vals[1]
    if fn["form"] == "mul":
        return vals[0] * vals[1]
    if fn["form"] == "neg":
        return -vals[0]
    return abs(vals[0])


def _grade_b(case, observed):
    if not _keys(observed, ("effects",)) or type(observed["effects"]) is not list:
        return False
    if not _effects_ok(observed["effects"]):
        return False
    simulated = _simulate(case)
    return _same(observed["effects"], case["expected"]["effects"]) and _same(observed["effects"], simulated)


def _effects_ok(effects):
    for effect in effects:
        if type(effect) is not dict or effect.get("op") not in _OPS:
            return False
        op = effect["op"]
        if op == "wait" and not _keys(effect, ("op",)):
            return False
        if op == "notify" and (not _keys(effect, ("op", "value")) or not _is_int(effect["value"])):
            return False
        if op in ("suspend", "resume", "cancel") and (not _keys(effect, ("op", "handle")) or not _is_int(effect["handle"]) or effect["handle"] not in (201, 202)):
            return False
        if op == "dispatch":
            if not _keys(effect, ("op", "handle", "value")):
                return False
            if not _is_int(effect["handle"]) or effect["handle"] not in (201, 202) or not _is_int(effect["value"]):
                return False
    return True


def _simulate(case):
    state = copy.deepcopy(case["public"]["initial"])
    workers = state["workers"]
    out = []
    for event in case["public"]["events"]:
        out.extend(_step(_RULES[case["id"]], state, workers, event))
    return out


def grade_events(case, receipts):
    """Prevent credit for a right effect dispatched on the wrong event."""
    state = copy.deepcopy(case["public"]["initial"])
    events = case["public"]["events"]
    if len(receipts) != len(events):
        return False
    expected = [_step(_RULES[case["id"]], state, state["workers"], event) for event in events]
    return _same(receipts, expected) and grade(case, {"effects": sum(receipts, [])})


def _step(rule, state, workers, event):
    kind = event["type"]
    if rule == "notify" and kind == "arrival":
        return [{"op": "notify", "value": event["value"]}]
    if rule in ("resume_armed", "resume_then_dispatch") and kind == "timer":
        return _resume_pref(state, workers)
    if rule == "cancel_failed" and kind == "timer":
        return _cancel_if_failed(state, workers)
    if rule == "notify_failed" and kind == "timer":
        worker = _handle(workers, state["preference"])
        if worker and worker["status"] == "failed":
            return [{"op": "notify", "value": worker["result"]}]
        return []
    if rule == "notify_done_wait" and kind == "timer":
        worker = _handle(workers, state["preference"])
        if worker and worker["status"] == "done":
            return [{"op": "notify", "value": worker["result"]}]
        return [{"op": "wait"}]
    if rule == "suspend_busy" and kind == "timer":
        return _suspend_running(workers) if state["activity"] == "busy" else []
    if rule == "suspend_running" and kind == "timer":
        return _suspend_running(workers)
    if rule == "busy_wait_suspend":
        if kind == "arrival":
            return [{"op": "wait"}]
        return _suspend_running(workers)
    if rule == "dispatch_low_cancel" and kind == "timer":
        return [{"op": "cancel", "handle": worker["handle"]} for worker in workers if worker["status"] == "failed"]
    if kind != "arrival":
        return []
    value = event["value"]
    if rule == "dispatch_wait":
        return _dispatch(state, workers, value, False, "wait", False)
    if rule == "dispatch_noop":
        return _dispatch(state, workers, value, False, "none", False)
    if rule == "dispatch_fallback_wait":
        return _dispatch(state, workers, value, True, "wait", False)
    if rule == "dispatch_pref_noop":
        return _dispatch(state, workers, value, False, "none", False)
    if rule == "resume_then_dispatch":
        return _dispatch(state, workers, value, True, "wait", False)
    if rule == "dispatch_ignore_busy":
        return _dispatch(state, workers, value, True, "wait", True)
    if rule == "cancel_then_dispatch":
        effects = _cancel_if_failed(state, workers)
        effects.extend(_dispatch(state, workers, value, True, "wait", False))
        return effects
    if rule == "dispatch_low_cancel":
        return _dispatch(state, workers, value, True, "none", False)
    return []


def _dispatch(state, workers, value, fallback, blocked, ignore_busy):
    if not ignore_busy and state["activity"] != "idle":
        return [{"op": "wait"}] if blocked == "wait" else []
    if _running(workers) >= state["capacity"]:
        return [{"op": "wait"}] if blocked == "wait" else []
    worker = _pick(workers, state["preference"], fallback)
    if worker is None:
        return [{"op": "wait"}] if blocked == "wait" else []
    worker["status"] = "running"
    return [{"op": "dispatch", "handle": worker["handle"], "value": value}]


def _resume_pref(state, workers):
    if state["timer"] <= 0:
        return []
    worker = _handle(workers, state["preference"])
    if worker and worker["status"] == "suspended":
        worker["status"] = "running"
        return [{"op": "resume", "handle": worker["handle"]}]
    return []


def _cancel_if_failed(state, workers):
    worker = _handle(workers, state["preference"])
    if worker and worker["status"] == "failed":
        return [{"op": "cancel", "handle": worker["handle"]}]
    return []


def _suspend_running(workers):
    effects = []
    for worker in workers:
        if worker["status"] == "running":
            worker["status"] = "suspended"
            effects.append({"op": "suspend", "handle": worker["handle"]})
    return effects


def _running(workers):
    return sum(worker["status"] == "running" for worker in workers)


def _handle(workers, handle):
    for worker in workers:
        if worker["handle"] == handle:
            return worker
    return None


def _pick(workers, preference, fallback):
    ready = [worker for worker in workers if worker["status"] == "ready"]
    if preference in (201, 202):
        chosen = _handle(ready, preference)
        if chosen or not fallback:
            return chosen
    return ready[0] if ready else None


def _same(left, right):
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return set(left) == set(right) and all(_same(left[key], right[key]) for key in left)
    if type(left) is list:
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return left == right
