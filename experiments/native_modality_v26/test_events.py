import json
import tempfile
import threading
import unittest
from pathlib import Path

from .decision import Choice, Decision, EndOfBudget
from .evaluate import reactive
from .events import Event, Inbox, Wake, choose_reaction
from .panel.cases import b_cases
from .reactive_audit import Condition, InvalidTrace, compare, reconstruct


class FixtureScores:
    """Recorded score vectors for contract tests, not a model or evaluated policy."""

    def __init__(self, *scores):
        self.scores = iter(scores)

    def choose(self, messages, choices, cancelled):
        return {"scores": next(self.scores)}


class EventTests(unittest.TestCase):
    def test_idle_and_unsubscribed_changes_do_not_wake(self):
        queue = Inbox()
        objectives = [{"id": 402, "mask": 9}, {"id": 404, "mask": 8}]
        self.assertEqual(queue.deliver(objectives, Event(Wake.RESOURCE, 2)), 0)
        self.assertIsNone(queue.take(0))
        event = Event(Wake.TIMER, 2000)
        self.assertEqual(queue.deliver(objectives, event), 2)
        self.assertEqual(queue.take(0), (402, event))
        self.assertEqual(queue.take(0), (404, event))
        self.assertIsNone(queue.take(0))

    def test_action_and_operand_are_independent_grants(self):
        workers = [{"handle": i, "status": "ready", "result": 0} for i in [202, 201]]
        state = {"workers": workers, "capacity": 1}
        for scores, expected in (([0, 3], 201), ([2, 0], 202)):
            decision = Decision(FixtureScores([0, 0, 0, 7, 0], scores), threading.Event())
            action = choose_reaction(decision, "Run a worker", state, {"kind": "timer"})
            self.assertEqual((action.op, action.handle), (33, expected))
        state["capacity"] = 0
        decision = Decision(FixtureScores([1, 0, 0, 0]), threading.Event())
        self.assertEqual(choose_reaction(decision, "Run", state, {}).op, 90)
        self.assertNotIn(33, decision.trace[0]["alternatives"])

    def test_low_confidence_handoff_once_and_literal_not_a_command(self):
        menu = [Choice(95, "value 95"), Choice(0, "zero")]
        first = Decision(FixtureScores([9, 0]), threading.Event(), fallback=FixtureScores())
        self.assertEqual(first.score("", "operand", menu), 95)
        self.assertFalse(first.escalated)
        decision = Decision(FixtureScores([0, 0]), threading.Event(), remaining=2,
                            fallback=FixtureScores([0, 7]))
        self.assertEqual(decision.score("", "operand", menu), 0)
        self.assertTrue(decision.escalated)
        with self.assertRaises(EndOfBudget):
            decision.score("", "operand", menu)

    def test_cancel_after_score_cannot_publish(self):
        class Late:
            def choose(self, messages, choices, cancelled):
                cancelled.set()
                return {"scores": [0, 1]}
        d = Decision(Late(), threading.Event())
        with self.assertRaises(InterruptedError):
            d.score("", "operand", [Choice(0, "zero"), Choice(1, "one")])
        self.assertEqual(d.trace, [])


class EventAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        # A tie at the native head must hand off before the wait is executed.
        class Tie:
            def choose(self, messages, choices, cancelled):
                return {"scores": [0] * len(choices), "ids": list(range(len(choices)))}

        class Wait:
            def choose(self, messages, choices, cancelled):
                return {"scores": [8] + [0] * (len(choices)-1),
                        "ids": list(range(32, 32+len(choices)))}

        self.case = next(case for case in b_cases() if case["id"] == "B02b")
        trace = []
        effects = reactive(self.case["public"], Tie(), Wait(), Condition("hybrid"), trace)
        self.row = dict(id=self.case["id"], arm="hybrid", variant="normal", execution="simulation",
                        trace=trace, observed=effects, ms=1)

    def test_partial_run_keeps_full_denominator_and_both_routes(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            (Path(root)/"B02b.json").write_text(json.dumps(self.row))
            summary = json.loads(compare([Path(root)]))["arms"]["hybrid"]
        self.assertEqual((summary["passed"], summary["recorded"], summary["total"]), (1, 1, 32))
        self.assertEqual(summary["completed_calls"], {"gs1": 1, "qwen": 1})
        self.assertEqual(summary["pairs"], 0)

    def test_correct_inactivity_cannot_replace_selected_wait(self) -> None:
        self.row["observed"] = [[]]
        with self.assertRaises(InvalidTrace):
            reconstruct(self.case, self.row)

    def test_wrong_provider_ids_rejected_even_when_outcome_matches(self) -> None:
        last = self.row["trace"][-1]
        last["provider_ids"] = list(range(len(last["labels"])))
        with self.assertRaises(InvalidTrace):
            reconstruct(self.case, self.row)

    def test_interrupted_handoff_counts_only_verified_primary_call(self) -> None:
        del self.row["observed"]
        self.row["error"] = "ConnectionError"
        self.row["trace"].pop()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"B02b.json"
            path.write_text(json.dumps(self.row))
            summary = json.loads(compare([Path(root)]))["arms"]["hybrid"]
            self.assertEqual(summary["failed_execution"], ["B02b"])
            self.assertEqual(summary["completed_calls"], {"gs1": 1})
            self.row["trace"][-1]["route"] = "fallback"
            path.write_text(json.dumps(self.row))
            with self.assertRaises(InvalidTrace):
                compare([Path(root)])
