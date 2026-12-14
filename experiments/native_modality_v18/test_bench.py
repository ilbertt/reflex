"""Run with python -m unittest experiments.native_modality_v18.test_bench."""
import copy
import unittest

from experiments.native_modality_v18.bench import MAX, MIN, audit, dataset, text_run


class Benchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = dataset()
        cls.held = {p["family"]: p["source"] for p in cls.pairs if p["split"] == "test"}

    def test_paired_execution(self):
        report = audit(self.pairs)
        self.assertEqual(sum(r["cases"] for r in report.values()), 4400)
        self.assertEqual(report["test"]["families"], 16)
        self.assertGreater(report["test"]["overflows"], 0)

    def test_no_training_skeletons(self):
        pairs = copy.deepcopy(self.pairs)
        pairs[-1]["actions"] = pairs[0]["actions"]
        with self.assertRaises(AssertionError):
            audit(pairs)

    def test_memory_and_checked_boundaries(self):
        for name, xs, s, expected in [
            ("prefix_in_place", [4, -2, 1], 5, [0, 3, 5, [4, 2, 3]]),
            ("prefix_in_place", [5, 1, MAX], 2, [6, 0, 2, [5, 1, MAX]]),
            ("bounded_increment", [], MAX, [0, MAX, MAX, []]),
            ("state_append_count", [-1, -3, 2], -5, [0, -3, -3, [-1, -3, 2]]),
            ("compose_abs_double", [], MIN, [6, 0, MIN, []]),
            ("median_of_three", [MAX, MIN, 1], 0, [0, 1, 0, [MAX, MIN, 1]]),
            ("swap_ends", [MIN, 9], 2, [0, 2, 2, [9, MIN]]),
            ("equal_pairs", [0] * 64, 0, [0, 2016, 0, [0] * 64]),
        ]:
            self.assertEqual(text_run(self.held[name], xs, s), expected)

    def test_text_sandbox(self):
        for source in ["import os", "return xs.__class__, s", "return 1 << 5000, s",
                       "return sum(range(4096)), s", "xs[0] = 4\n    while True: pass"]:
            response = "def solve(xs, s):\n    " + source
            self.assertEqual(text_run(response, [3], -1), [-1, 0, -1, [3]])
        self.assertEqual(text_run("def f(xs,state): return 1,state", [], 0), [-1, 0, 0, []])
        answer = "```python\ndef solve(xs,s): return s & 1, s\n```"
        self.assertEqual(text_run(answer, [], -3), [0, 1, -3, []])
