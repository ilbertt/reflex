"""Held-out behavioral oracle. Never imported by the controller or model service."""
from pathlib import Path
import hashlib
import json

PANEL = Path(__file__).with_name("frozen.json")
DIGEST = "52addbedea6d042fa40a968915e40c239ace223a6df4332a5c1e3cd9c5c249c0"
GRAPH = ("modeCode", "seed", "tape", "lowering")
DISPLAY = ("size", "position", "visible", "cmp", "threshold")
CONFIG = GRAPH + DISPLAY + ("event", "period")


def _equal(left, right, fields):
    return all(left[k] == right[k] for k in fields)


def _values(sid, turn, rows):
    """Desired scalar behavior. The order of old slots follows the fixture."""
    a, *more = rows[-1]
    total = sum(r[0] for r in rows) if sid != "C01" else None
    if sid in {"R01", "E02"}:
        return [a-more[0], sum(r[1] for r in rows)]
    if sid == "R02":
        return [sum(r[1] for r in rows), more[1]]
    if sid == "R03":
        return [a-293]
    if sid == "R04":
        return [a-more[0], total]
    if sid == "R05":
        return [a, more[0]]
    if sid in {"R06", "E06"}:
        return [total, sum(r[1] for r in rows)]
    if sid in {"E01", "P01", "P03"}:
        return [total]
    if sid == "E03":
        return [9*a]
    if sid == "E04":
        return [more[0]-a]
    if sid in {"E05", "P04"}:
        return [a*more[0]]
    if sid == "C01":
        return [sum(x for date, x in rows if date[:7] == "2026-12")]
    if sid == "C02":
        return [sum(x > 43 for x, in rows)]
    if sid == "C03":
        return [sum(y for x, y in rows if x < 11)]
    if sid == "C04":
        return [sum(x*y for x, y in rows)]
    if sid == "C05":
        return [sum(x*y for x, y in rows if x > 0)]
    if sid == "C06":
        used = sum(r[1] for r in rows)
        return [total, used, total-used]
    if sid == "P02":
        return [a-more[0]]
    if sid == "P05":
        return [sum(x-y for x, y in rows) if turn else total]
    if sid == "P06":
        return [a+(53 if turn else 37)]
    raise ValueError(sid)


def _targets(case, view):
    # Stable identity, never sort on numeric handles, displayed value or position.
    refs = [row[1] for row in case["setup"] if row[0] == 12]
    before = {f["id"]: f for f in case.get("_before", {}).get("functions", [])}
    now = {f["id"]: f for f in view["functions"]}
    if len(now) != len(view["functions"]) or set(refs) != set(before):
        raise ValueError("duplicate or missing initial function")
    existing = [now[i] for i in refs]
    if not all(f["visible"] for f in existing):
        raise ValueError("hidden original output")
    added = [f for i, f in now.items() if i not in refs and f["visible"]]
    return [before[i] for i in refs], existing + added


def _check(case, turn, view, rows):
    sid = case["id"]
    if view["rows"] != rows or view["title"] != case.get("_before", {}).get("title", ""):
        return False
    fields = [r for r in case["setup"] if r[0] == 11]
    expected = [(r[1], ("", "number", "text", "date")[r[2]],
                 bytes(r[3:]).rstrip(b"\0").decode("ascii")) for r in fields]
    if [(c["id"], c["type"], c["name"]) for c in view["columns"]] != expected:
        return False
    old, targets = _targets(case, view)
    results = _values(sid, turn, rows)
    if len(targets) != len(results):
        return False
    if any(not f["tape"] or f["timerError"] or type(f["result"]) is not int
           for f in view["functions"]):
        return False
    if sid[0] in "RE" and len(view["functions"]) != len(results):
        return False
    # Neither a display nor a subscription edit is authority to change code.
    for j, prior in enumerate(old):
        current = targets[j]
        if sid.startswith("E") and j == int(sid == "E06"):
            if not _equal(prior, current, GRAPH + DISPLAY):
                return False
            event, period = dict(E01=(1, None), E02=(0, None), E03=(2, 947),
                                 E04=(2, 673), E05=(1, None), E06=(1, None))[sid]
            if current["event"] != event or (period is not None and current["period"] != period):
                return False
        elif j == 0 and sid in ("R01", "R02", "R03", "R04", "R05"):
            allow = {"R01": ("size",), "R05": ("cmp", "threshold")}.get(sid, GRAPH)
            if not _equal(prior, current, set(CONFIG)-set(allow)):
                return False
        elif not _equal(prior, current, CONFIG):
            return False
    if [f["result"] for f in targets] != results:
        return False
    primary = targets[0]
    if sid == "R01" or (sid == "P04" and turn):
        return primary["size"] == 2
    if sid == "R05" or (sid == "P03" and turn):
        limit = 107 if sid == "R05" else 28
        return (primary["cmp"] == 14 and primary["threshold"] == limit
                and bool(primary["red"]) == (results[0] > limit))
    if sid == "P01" and turn:
        return primary["event"] == 1
    if sid == "P02" and turn:
        return primary["position"] == 2
    return True


def acceptable(case, turn_index, view):
    """Visible admission only. Do not send an answer or error to the model."""
    try:
        return _check(case, turn_index, view, case["rows"])
    except (ValueError, KeyError, TypeError, IndexError):
        return False


def _final(case, view, states):
    turn = len(case["turns"])-1
    if len(states) != len(case["hidden"]) or not acceptable(case, turn, view):
        return False
    rows = list(case["rows"])
    old = {f["id"]: f for f in view["functions"]}
    for row, (automatic, invoked) in zip(case["hidden"], states):
        rows.append(row)
        if automatic["rows"] != rows or not _check(case, turn, invoked, rows):
            return False
        for state in (automatic, invoked):
            if (state["columns"] != view["columns"] or state["title"] != view["title"]
                    or len(state["functions"]) != len(old)):
                return False
            for f in state["functions"]:
                if f["timerError"] or not _equal(f, old[f["id"]], CONFIG):
                    return False
        after = {f["id"]: f for f in invoked["functions"]}
        for f in automatic["functions"]:
            fid = f["id"]
            # Append subscribers must have the complete result before invocation.
            # Manual and long-timer setups must retain the previous value.
            if f["event"] == 1:
                if not _equal(f, after[fid], ("result", "red")):
                    return False
            elif case["id"].startswith("E") and not _equal(f, old[fid], ("result", "red")):
                return False
        old = after
    return True


def final(case, view, states):
    """Outcome after cold boot and four cumulative disconnected probes."""
    try:
        return _final(case, view, states)
    except (ValueError, KeyError, TypeError, IndexError):
        return False


if __name__ == "__main__":
    from .author import CASES

    if not __debug__:
        raise RuntimeError("Enable assertions for fixture validation.")
    assert hashlib.sha256(PANEL.read_bytes()).hexdigest() == DIGEST
    cases = json.loads(PANEL.read_text())
    assert cases == CASES
    assert [c["id"] for c in cases] == [f"{g}{n:02}" for g in "RECP" for n in range(1, 7)]
    assert sum(len(c["turns"]) for c in cases) == 30
    for case in cases:
        fields = [r[1] for r in case["setup"] if r[0] == 11]
        refs = [r[1] for r in case["setup"] if r[0] == 12]
        assert set(case["select"]) <= set(fields+refs)
        assert len(case["hidden"]) == 4
        rows = list(case["rows"])
        for i, t in enumerate(case["turns"]):
            assert t["request"] != t["clarify"] and _values(case["id"], i, rows)
        results = [_values(case["id"], i, rows)]
        for row in case["hidden"]:
            rows.append(row)
            results.append(_values(case["id"], i, rows))
        assert all(len(r) == len(fields) for r in rows)
        assert all(len(set(col)) >= 2 for col in zip(*results)), case["id"]
        assert not acceptable(case, 0, {}) and not final(case, {}, [])
    print(DIGEST, "24 sessions, 30 initial turns, 96 cumulative probes")

