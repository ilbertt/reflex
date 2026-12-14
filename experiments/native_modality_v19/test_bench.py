"""Corpus acceptance checks. Run with assertions enabled on Boat."""
import copy
import unittest

from . import bench


class Benchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = bench.dataset()
        cls.by_id = {r["id"]:r for r in cls.pairs}

    def test_execution_and_splits(self):
        report = bench.audit(self.pairs)
        self.assertGreaterEqual(report["train"]["canonical"], 128)
        self.assertEqual(sum(report[c]["checks"] for c in "ABCDE"), 48*43)
        self.assertEqual(len(report["behavioral_overlap"]), 16)
        self.assertGreater(report["E"]["overflows"], 0)

    def test_actual_permutation_and_fresh_inputs(self):
        for r in self.pairs:
            if r["cohort"] in ("A","B"):
                anchor = self.by_id["train."+r["family"]]
                self.assertEqual(bench.canonical(anchor["actions"]), bench.canonical(r["actions"]))
                def inputs(p):
                    return {(tuple(x),s) for x,s,*_ in p["public"]+p["hidden"]}
                self.assertFalse(inputs(r) & inputs(anchor))
                if r["cohort"]=="B":
                    self.assertNotEqual(anchor["actions"], r["actions"])

    def test_no_canonical_inflation(self):
        original = self.by_id["train.cap"]["actions"]
        replacement = copy.deepcopy(original)
        next(a for a in replacement if a[0]==5)[2] = 15
        self.assertEqual(bench.canonical(original), bench.canonical(replacement))
        cmp = next(a for a in replacement if a[0]==9)
        cmp[2], cmp[3] = cmp[3], cmp[2]
        self.assertNotEqual(bench.canonical(original), bench.canonical(replacement))

    def test_overlap_rejection(self):
        rows = copy.deepcopy(self.pairs)
        target = next(r for r in rows if r["cohort"]=="C")
        target["actions"] = rows[0]["actions"]
        with self.assertRaises(AssertionError):
            bench.audit(rows)

    def test_observable_state_and_order(self):
        def evaluate(key, x, s):
            return bench.text_run(self.by_id["test."+key]["source"], x, s)
        self.assertEqual(evaluate("records_0",[1,2],3),[0,3,9,[4,5]])
        self.assertEqual(evaluate("records_0",[1,bench.MAX],1),[6,0,1,[1,bench.MAX]])
        self.assertEqual(evaluate("early_equal",[bench.MAX,1,-1],0),
                         [6,0,0,[bench.MAX,1,-1]])
        self.assertEqual(evaluate("early_equal",[bench.MAX,1,-1],1),
                         [0,bench.MAX,1,[bench.MAX,1,-1]])
        self.assertEqual(evaluate("pair_tie",[3,3,3,3],3),[0,6,3,[3,3,3,3]])
        self.assertEqual(evaluate("loop_call_negate",[bench.MIN],0),[6,0,0,[bench.MIN]])
