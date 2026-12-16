"""Private, offline adjudication only. Never import into a controller or guest."""
from collections import Counter
import hashlib
import json
from pathlib import Path


PANEL = Path(__file__).with_name("frozen.json")


def _same(got, expected):
    return type(got) is type(expected) and got == expected


def _row(got, expected):
    return (isinstance(got, (list, tuple)) and len(got) == len(expected)
            and all(_same(x, y) for x, y in zip(got, expected)))


def check_rows(state, rows):
    """Call after append, preview, confirm, abort and restart to catch data loss."""
    actual = state.get("rows")
    if not isinstance(actual, (list, tuple)) or len(actual) != len(rows):
        return ["row count"]
    return [f"row {i}" for i, (got, wanted) in enumerate(zip(actual, rows))
            if not _row(got, wanted)]


def check(state, expect):
    """Compare a projected guest snapshot to one turn or one sequential probe.

    Errors name mismatched observations. Do not send them to the model.
    The driver owns revision, program identity, append and interruption checks.
    """
    if not isinstance(state, dict):
        return ["missing state"]
    errors = []
    for key, wanted in expect.items():
        got = state.get(key)
        if key == "columns":
            valid = isinstance(got, (list, tuple)) and len(got) == len(wanted)
            if valid:
                valid = all(isinstance(c, dict) and isinstance(c.get("name"), str)
                            and c["name"].casefold() == label.casefold()
                            for c, label in zip(got, wanted))
        elif key == "big":
            valid = _same(state.get("size"), 2 if wanted else 1)
        elif key == "red":
            valid = type(got) in (bool, int) and got in (0, 1) and bool(got) == wanted
        elif key in ("event", "position", "result"):
            valid = key in state and _same(got, wanted)
        elif key == "row":
            rows = state.get("rows")
            valid = (isinstance(rows, (list, tuple)) and bool(rows)
                     and _row(rows[-1], wanted))
        else:
            raise ValueError(f"Unknown panel key {key!r}")
        if not valid:
            errors.append(key)
    return errors


def _reference(sid, turn, rows):
    """Independently recompute the fixture numbers at authoring/replay time.

    This is deliberately separate from check(). It is never an evaluator
    fallback and has no access to the implementation being measured.
    """
    a, *rest = rows[-1]
    if sid in ("S01", "S06"):
        return sum(r[0] for r in rows)
    if sid == "S02":
        return a - 347
    if sid == "S03":
        return rest[0] - a if turn >= 3 else a - rest[0]
    if sid == "S04":
        return sum(r[1] for r in rows)
    if sid == "S05":
        return a * rest[0] - 37
    if sid == "S07":
        return a - 23
    if sid == "S08":
        return sum(seconds * plays for _, seconds, plays in rows)
    if sid == "S09":
        return max(0, a - 54)
    if sid == "S10":
        return a + rest[1]
    if sid == "S11":
        return sum(1 for r in rows if r[0] > 29)
    if sid == "S12":
        return a * 9 - rest[0] * 9
    raise ValueError(sid)


def validate(panel):
    """Fixture and judge self-check. Requires normal Python assertions."""
    if not __debug__:
        raise RuntimeError("Enable assertions for the panel self-check")
    assert [s["id"] for s in panel] == [f"S{i:02d}" for i in range(1, 13)]
    count = Counter(sessions=len(panel))
    for session in panel:
        sid = session["id"]
        assert set(session) == {"id", "turns", "novel", "hidden"}
        assert type(session["novel"]) is bool
        count["novel"] += int(session["novel"])
        rows = []
        columns = session["turns"][0]["expect"]["columns"]
        assert 1 <= len(columns) <= 6
        assert len(set(c.casefold() for c in columns)) == len(columns)
        assert all(1 <= len(c) <= 16 and c.isascii() for c in columns)
        assert all(c in session["turns"][0]["ask"] for c in columns)
        prior = {}
        for i, turn in enumerate(session["turns"]):
            count["turns"] += 1
            assert set(turn) <= {"ask", "clarify", "select", "point", "abort", "append", "expect"}
            assert turn["ask"] and turn["clarify"] and turn["ask"] != turn["clarify"]
            expect = turn["expect"]
            assert expect["columns"] == columns
            if turn.get("abort"):
                count["aborts"] += 1
                assert expect == prior and not turn.get("append")
            if "select" in turn:
                count["selections"] += 1
                assert all(0 <= j < len(columns) for j in turn["select"])
            if "point" in turn:
                count["points"] += 1
                assert turn["point"] == expect["position"] in (0, 1, 2)
            if expect.get("event") == 1:
                count["transitions"] += 1
                assert prior["event"] == 0 and turn["append"]
                assert expect["result"] != prior["result"]
            rows.extend(turn.get("append", []))
            if i:
                assert _same(expect["result"], _reference(sid, i, rows)), (sid, i)
            if "red" in expect:
                assert expect["red"] is (expect["result"] > 173)
            prior = expect

        assert len(session["hidden"]) == 4
        outcomes = set()
        for probe in session["hidden"]:
            count["probes"] += 1
            rows.append(probe["row"])
            expected = _reference(sid, len(session["turns"]), rows)
            assert _same(probe["result"], expected), (sid, probe)
            outcomes.add(expected)
            if sid == "S06":
                assert probe["red"] is (expected > 173)
        assert len(outcomes) >= 3 and len(rows) <= 32
        assert all(len(row) == len(columns) for row in rows)
        for col in zip(*rows):
            assert all(type(cell) is type(col[0]) for cell in col)
            for cell in col:
                assert ((type(cell) is int and -(2**31) <= cell < 2**31)
                        or (type(cell) is str and cell.isascii() and len(cell) <= 16))
        actual = dict(columns=[dict(id=j + 90, name=c.lower()) for j, c in enumerate(columns)],
                      rows=rows, result=expected, red=probe.get("red", False))
        assert not check_rows(actual, rows)
        assert not check(actual, probe)
        assert not check(actual, {"columns": columns})
        assert check(dict(actual, result=expected + 1), probe) == ["result"]
        assert check_rows(actual, rows[:-1])
        assert check(dict(actual, rows=rows[:-1]), probe)
        assert check(dict(actual, columns=[]), {"columns": columns})
    assert count["transitions"] >= 2 and count["novel"] >= 3
    assert min(count[k] for k in ("selections", "points", "aborts")) >= 1
    assert check({"result": False}, {"result": 0}) == ["result"]
    assert check({}, {"result": None}) == ["result"]
    assert check({"size": 1}, {"big": True}) == ["big"]
    assert check({"red": True}, {"red": False}) == ["red"]
    assert check({"position": 0}, {"position": 2}) == ["position"]
    assert check({"event": 0}, {"event": 1}) == ["event"]
    return dict(count)


if __name__ == "__main__":
    raw = PANEL.read_bytes()
    print(json.dumps(dict(sha256=hashlib.sha256(raw).hexdigest(),
                          counts=validate(json.loads(raw))), sort_keys=True))
