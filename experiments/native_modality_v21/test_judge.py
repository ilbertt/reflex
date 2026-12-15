import tempfile
import unittest
from pathlib import Path
from experiments.native_modality_v17.corpus.build import engines
from experiments.native_modality_v21 import judge as J


def _vm(real):
    def vm(code, xs, s):
        xs = list(xs)
        if code == "late":
            return (0, xs[0] + s, s, xs, 2)
        if code == "zero":
            return (0, 2, 0, xs, 1)
        if code == "ovf":
            return (6, 0, s, xs, 4)
        if code == "dirty":
            return (6, 0, 9, xs, 4)
        if code == "false":
            return (0, 0, s, xs, 1)
        if code == "mut":
            return (6, 0, s, [9], 1)
        return real(code, xs, s)
    return vm


class Harness(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.real = engines(Path(self.tmp.name))[0]
        self.vm = _vm(self.real)
        self.lower = J.lower
        J.lower = lambda actions: {("ok",): "late", ("bad",): "zero", ("ovf",): "ovf",
                                   ("dirty",): "dirty", ("false",): "false", ("mut",): "mut"}[tuple(a[0] for a in actions)]

    def tearDown(self):
        J.lower = self.lower
        self.tmp.cleanup()

    def _row(self, ident, y, hidden=None):
        public = [[[1], 0, y, 0] for _ in range(6)]
        row = {"id": ident, "public": public, "probes": [[[9], 9, 9, 9]] * 12, "hidden": hidden or []}
        return row

    def test_first_versus_later_and_hidden(self):
        rows = [self._row("a", 1, hidden=[[[8], 1, 0, 0]])]
        preds = {"a": [{"actions": [["bad"]], "stopped": True}, {"actions": [["ok"]]}]}
        bare = [self._row("a", 1)]
        self.assertEqual(J.select(self.vm, rows, preds)["a"]["selected"], 1)
        self.assertEqual(J.select(self.vm, rows, preds), J.select(self.vm, bare, preds))
        both = {"a": [{"actions": [["ok"]]}, {"actions": [["bad"]]}]}
        self.assertEqual(J.select(self.vm, bare, both)["a"]["selected"], 0)
        self.assertEqual(J.select(self.real, [], {}) , {})

    def test_overflow_and_false_positive(self):
        row = self._row("o", None)
        preds = {"o": [{"actions": [["dirty"]]}, {"actions": [["false"]]}, {"actions": [["mut"]]},
                       {"actions": [["ovf"]], "stopped": False}, {"actions": [["ovf"]]}]}
        got = J.select(self.vm, [row], preds)["o"]
        self.assertEqual(got["selected"], 4)
        self.assertEqual(got["statuses"][:4], ["overflow", "overflow", "input", "incomplete"])
        self.assertGreater(got["calls"], 0)

    def test_score_and_recheck(self):
        hidden = [[[3], 4, 7, 4]]
        row = self._row("s", 1, hidden=hidden)
        preds = {"s": [{"actions": [["bad"]]}, {"actions": [["ok"]]}]}
        decisions = J.select(self.vm, [row], preds)
        scored = J.score(self.vm, [row], preds, decisions)["s"]
        self.assertFalse(scored["first"])
        self.assertTrue(scored["correct"])
        self.assertEqual(scored["passed"], [1])
        self.assertIsNone(scored["failure"])
        tampered = {"s": {"selected": 0, "statuses": [], "calls": 0, "steps": 0}}
        bad = J.score(self.vm, [row], preds, tampered)["s"]
        self.assertTrue(bad["wrong"])
        self.assertEqual(bad["failure"], "public-recheck")
        with self.assertRaises(ValueError):
            J.score(self.vm, [{"id": "z"}], {}, {})

    def test_leakage(self):
        orig = J.canonical, J.topology
        J.canonical = lambda a: ("c", len(a)) if isinstance(a, list) else None
        J.topology = lambda a: ("t", a[0]) if isinstance(a, list) and a else None
        try:
            training = [{"id": "t", "request": "Add One", "actions": [[1]], "family": "add"}]
            private = [
                {"id": "p1", "request": "add one", "paraphrase": "z", "actions": [[1]], "family": "add"},
                {"id": "p2", "request": "other", "paraphrase": "q", "actions": [[2], [3]], "family": "mul"},
            ]
            report = J.audit(training, private)
        finally:
            J.canonical, J.topology = orig
        self.assertIn("p1", report["exact"])
        self.assertIn("p1", report["canonical"])
        self.assertIn("p1", report["family"])
        self.assertIn("p1", report["wording"])
        self.assertNotIn("p2", report["exact"])
        self.assertTrue(J.audit([], private)["clean"])
        with self.assertRaises(ValueError):
            J.select(self.vm, [{"id": "m", "public": "no"}], {"m": "bad"})

    def test_real_machine_public_failure_and_overflow(self):
        J.lower = self.lower
        graph=[[22,0,1,0,0,0],[23,0,0,0,0,0],[24,0,1,0,0,0],
               [3,1,0,0,0,0],[5,2,1,0,0,0],[6,3,1,2,0,0],[13,3,0,0,0,0]]
        row=self._row('x',1,hidden=[[[],2147483647,None,2147483647]])
        preds={'x':[{'actions':graph}]}
        s=J.select(self.vm,[row],preds)
        self.assertTrue(J.score(self.vm,[row],preds,s)['x']['first'])
        row['public'][0][2]=2
        s=J.select(self.vm,[row],preds)
        self.assertFalse(J.score(self.vm,[row],preds,s)['x']['first'])


if __name__ == "__main__":
    unittest.main()
