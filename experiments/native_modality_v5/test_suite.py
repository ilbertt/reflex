import unittest
from dataclasses import replace
from . import suite
from .suite_cases import HELD, revised
from .suite_audit import negative


class BenchmarkTests(unittest.TestCase):
    def test_splits_and_negative_controls(self):
        test=suite.cases("test")
        train=suite.cases("train")
        self.assertEqual(len(test),43)
        self.assertTrue({c.seed for c in test}.isdisjoint(c.seed for c in train))
        self.assertTrue({(l.source,l.wake) for l in HELD}.isdisjoint(
            (c.spec.source,c.spec.wake) for c in train if c.spec.family=="image"))
        for c in test:
            self.assertTrue(negative(c)["wrong_valid_program_rejected"])

    def test_generated_graph_equivalence(self):
        for c in suite.cases("demo"):
            scores=[]
            for arm in ("inline","memory"):
                w=suite.setup(c, suite.reference_library() if arm=="memory" else None)
                suite.apply(w,suite.teacher(c,arm=arm,world=w))
                scores.append(suite.verify(c,w))
            self.assertTrue(all(s["success"] for s in scores))
            self.assertEqual(scores[0]["jobs_completed"],scores[1]["jobs_completed"])
            self.assertGreater(scores[0]["events"],0)

    def test_live_committed_changes_are_distinguishable(self):
        for c in suite.cases("demo"):
            rows=iter((c,revised(c)))
            def emit(_,w):
                row=next(rows)
                packets=suite.teacher(row,world=w)
                suite.apply(w,packets)
                return packets
            session=suite.live(c,emit)
            self.assertTrue(session["success"])
            self.assertGreater(session["old_policy_incorrect_events"],0)
            self.assertEqual(session["worker_neural_modules"],[[],[]])
            self.assertGreater(session["pending_at_change"],0)

    def test_unchanged_live_behavior_cannot_pass(self):
        c=suite.cases("demo")[2]
        calls=iter((c, replace(c,prior=c.spec)))
        def same(_,world):
            row=next(calls)
            return list(suite.apply(world,suite.teacher(row,world=world)).catalog())
        session=suite.live(c,same)
        self.assertTrue(session["initial"])
        self.assertFalse(session["changed"])
        self.assertFalse(session["success"])
