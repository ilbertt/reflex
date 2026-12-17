import threading
import unittest

from .decision import Choice, Decision, EndOfBudget
from .events import Event, Inbox, Wake, choose_reaction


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
