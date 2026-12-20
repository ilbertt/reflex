"""Reconstruct B from score vectors before comparing matched outcomes. No model calls."""
import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Final, TypedDict

from .decision import EndOfBudget
from .benchmark import quantile
from .evaluate import MODELS, grade_records, reactive
from .panel.cases import b_cases
from .panel.check import verify
from .panel.judge import grade_events


class InvalidTrace(ValueError):
    """A stored observation or transition cannot be explained by its scores."""


class MissingReply(InvalidTrace):
    """Replay reached a request for which the attempt recorded no scores."""


class Reply(TypedDict):
    scores: list[float]


@dataclass(frozen=True, slots=True)
class Condition:
    arm: str
    variant: str = "normal"


@dataclass(frozen=True, slots=True)
class Recorded:
    """Both numerical routes consume the same ordered transcript."""

    scores: list[Reply]
    objective: str

    def choose(self, messages, choices, cancelled) -> Reply:
        if not self.scores:
            raise MissingReply("Missing decision")
        return self.scores.pop()

    def answer(self, mode, turns, cancelled) -> str:
        return self.objective


FIELDS: Final = {
    "objective": ("from", "to"),
    "observation": ("event", "state", "event_index"),
    "decision": ("prompt", "labels", "alternatives", "selected", "escalation", "route"),
}


def reconstruct(case, row, *, archived_gs1: bool = False) -> None:
    """Reject unexplained effects. Only the original GS1 archive predates route fields."""
    arm = row["arm"]
    if (row["id"] != case["id"] or row["variant"] != "normal" or arm not in MODELS
            or row["execution"] != "simulation" or archived_gs1 and arm != "gs1"):
        raise InvalidTrace("Unexpected case or condition")
    trace = row["trace"]
    failed = "error" in row
    if failed and "observed" in row:
        raise InvalidTrace("Failed case also claims effects")
    if failed and not trace:
        # A failed objective request may have produced no replies at all.
        return
    scores = []
    for step in trace:
        if step["kind"] != "decision":
            continue
        p = step["probabilities"]
        if (not 1 <= len(p) <= 26 or any(not 0 <= v <= 1 for v in p)
                or not math.isclose(sum(p), 1.0, rel_tol=1e-10)):
            raise InvalidTrace("Malformed probability vector")
        if archived_gs1 and "scores" not in step:
            scores.append(Reply(scores=[math.log(v) if v else -1000.0 for v in p]))
        else:
            ids = step["provider_ids"]
            positional = ids == list(range(len(p)))
            qwen = arm == "qwen" or step["route"] == "fallback"
            if (not ids or len(ids) != len(p) or len(set(ids)) != len(p)
                    or any(type(i) is not int or i < 0 for i in ids) or positional == qwen):
                raise InvalidTrace("Wrong numerical provider ID convention")
            scores.append(Reply(scores=step["scores"]))
    restatement = trace[0]["to"] if arm == "objective" and trace else ""
    recorded = Recorded(scores[::-1], restatement)
    replay = []
    try:
        effects = reactive(case["public"], recorded, recorded, Condition(arm), replay)
    except (MissingReply, EndOfBudget) as stop:
        if not failed or (isinstance(stop, EndOfBudget) and row["error"] != "EndOfBudget"):
            raise InvalidTrace("Unexplained interruption") from stop
    else:
        if failed or effects != row["observed"]:
            raise InvalidTrace("Unexpected completion or effects")
    if recorded.scores or len(replay) != len(trace):
        raise InvalidTrace("Score count or effects disagree")
    for actual, expected in zip(trace, replay, strict=True):
        if actual["kind"] != expected["kind"]:
            raise InvalidTrace("Wrong trace order")
        if expected["kind"] == "decision" and not archived_gs1:
            if not all(math.isclose(x, y, rel_tol=1e-12) for x, y in zip(
                    actual["probabilities"], expected["probabilities"], strict=True)):
                raise InvalidTrace("Score and probability disagree")
        for field in FIELDS[expected["kind"]]:
            if archived_gs1 and field in ("route", "event_index") and field not in actual:
                continue
            if actual.get(field) != expected[field]:
                raise InvalidTrace(f"Replay differs: {field}")


def compare(paths: list[Path]) -> str:
    """Count failures in the full denominator; compare only jointly recorded cases."""
    if not __debug__:
        raise InvalidTrace("Enable panel assertions")
    digest = verify()
    suite = b_cases()
    ids = {case["id"] for case in suite}
    arms = {}
    coverage = {}
    for path in paths:
        rows = {f.stem: json.loads(f.read_text()) for f in path.glob("*.json")}
        names = {r["arm"] for r in rows.values()}
        if len(names) != 1 or not rows.keys() <= ids:
            raise InvalidTrace("Empty, mixed or unexpected records")
        arm = names.pop()
        if arm in arms:
            raise InvalidTrace("Multiple attempts require separate reports")
        hits, failures, calls = set(), [], Counter()
        for case in suite:
            key = case["id"]
            if key not in rows:
                continue
            row = rows[key]
            reconstruct(case, row)
            for step in row["trace"]:
                if step["kind"] == "objective":
                    calls["qwen_restatement"] += 1
                elif step["kind"] == "decision":
                    calls["qwen" if arm == "qwen" or step["route"] == "fallback" else "gs1"] += 1
            if "error" in row:
                failures.append(key)
            elif grade_events(case, row["observed"]):
                hits.add(key)
        grade = grade_records("B", path)
        if (set(grade["successes"]) != hits or grade["completed_calls"] != sum(calls.values())
                or grade["digest"] != digest or grade["covered"] != len(rows)):
            raise InvalidTrace("Replay and original grading disagree")
        decisions = [s for key in sorted(rows) for s in rows[key]["trace"] if s["kind"] == "decision"]
        service = [s["service_ms"] for s in decisions if s["service_ms"] is not None]
        elapsed = [s["elapsed_ms"] for s in decisions]
        overhead = [s["elapsed_ms"]-s["service_ms"] for s in decisions if s["service_ms"] is not None]
        restatement = [s["elapsed_ms"] for key in sorted(rows) for s in rows[key]["trace"]
                       if s["kind"] == "objective"]
        coverage[arm] = set(rows)
        arms[arm] = dict(total=len(ids), recorded=len(rows), missing=sorted(ids-rows.keys()),
                         failed_execution=failures, passed=len(hits), successes=sorted(hits),
                         completed_calls=calls, elapsed_ms=round(grade["elapsed_ms"], 3),
                         pairs=grade["pairs"], missed=grade["missed_effects"],
                         extra=grade["unnecessary_effects"], forced=sum(len(s["labels"]) == 1 for s in decisions),
                         handoffs=sum(s["escalation"] for s in decisions),
                         service_ms=percentiles(service), client_ms=percentiles(elapsed),
                         residual_ms=percentiles(overhead), restatement_ms=percentiles(restatement))
    contrasts = []
    for a, b in combinations(sorted(arms), 2):
        common = coverage[a] & coverage[b]
        left, right = (set(arms[key]["successes"]) & common for key in (a, b))
        contrasts.append(dict(left=a, right=b, shared=len(common), both=len(left & right),
                              left_only=sorted(left-right), right_only=sorted(right-left)))
    return json.dumps(dict(digest=digest, execution="simulation", arms=arms, contrasts=contrasts),
                      allow_nan=False, sort_keys=True)


def percentiles(values: list[float]) -> list[float]:
    return [round(quantile(values, q), 3) for q in (.5, .95)] if values else []


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, nargs="+")
    print(compare(parser.parse_args().records))
