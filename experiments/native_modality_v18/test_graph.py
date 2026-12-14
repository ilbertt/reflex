"""Boat: Python oracles versus the production R16 C interpreter."""
import math
import random
import tempfile
import unittest
from pathlib import Path

from experiments.native_modality_v17.corpus.build import engines
from reflex.graph import edit, lower, inspect_graph


def graph(*rows):
    return [list(row) + [0] * (6 - len(row)) for row in
            ((22, 0, 1), (23, 0), (24, 0, 1), *rows)]


class GraphTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            cls.run_vm = staticmethod(engines(Path(tmp))[0])

    def check(self, actions, xs, state, expect, rc=0, after=None, new=None):
        rows = lower(actions)
        self.assertEqual(rows, lower(actions))
        result = self.run_vm(rows, xs, state)
        self.assertEqual(result[:4], (rc, expect, state if new is None else new,
                                      xs if after is None else after))
        self.assertGreater(result[4], 0)

    def test_graph_edits(self):
        x = graph((2, 1, 0), (13, 1))
        draft = edit(x, [29, 4, 1, 3])
        self.assertEqual(inspect_graph(draft)["open"], [[4, 1]])
        self.assertIn([4, 1, [1]], inspect_graph(draft)["compatible"])
        with self.assertRaises(ValueError):
            lower(draft)
        changed = edit(draft, [26, 4, 0, 5, 3, 17, 0, 0, 0])
        self.check(changed, [9], 7, 17)
        changed = edit(changed, [27, 4, 0, 3, 3, 0, 0, 0, 0])
        self.check(changed, [9], 7, 7)
        self.assertEqual(edit(changed, [28, 4, 0]), draft)
        self.check(x, [9], 7, 1)
        self.assertEqual(inspect_graph(graph((14, 3)))["unresolved"], [[0, 3]])
        self.assertEqual(inspect_graph(x)["reachable"], [[0, 0]])

    def test_reject(self):
        for bad in [None, [], [[22]], [[True, 0, 0, 0, 0, 0]], graph((13, 0)),
                    graph((2, 0, 0), (13, 0)), graph((14, 0)),
                    graph((5, 1, 2**31), (13, 1)), graph((1, 1, 0, 0, 1)),
                    graph((14, 1), (23, 1), (24, 1, 0), (13, 1)),
                    graph((25, 1, 0), (14, 0)), graph((14, 1), (23, 1), (13, 0)),
                    graph((12, 1, 3, 0), (13, 1)), graph((2, 1, 0), (13, 1), (13, 1))]:
            self.assertTrue(inspect_graph(bad)["errors"])
            with self.assertRaises(ValueError):
                lower(bad)
        with self.assertRaisesRegex(ValueError, "register pressure"):
            lower(graph(*[(5, i, 0) for i in range(1, 18)],
                        *[(4, i) for i in range(1, 18)], (13, 1)))
        with self.assertRaisesRegex(ValueError, "code size"):
            lower(graph((3, 1), *[(4, 1)] * 96, (13, 1)))

    def test_cycles_and_fanout(self):
        rng = random.Random(1801)
        for _ in range(128):
            n = rng.randrange(2, 14)
            select = list(range(n))
            rng.shuffle(select)
            if rng.randrange(2):
                select[-1] = select[0]
            vals = rng.sample(range(-50, 50), n)
            actions = graph(*[(5, i + 1, x) for i, x in enumerate(vals)],
                            *[(25, 0, i + 1) for i in select], (14, 7), (23, 7),
                            *[(24, i, 0) for i in range(n)],
                            *[(7, n+i, 0 if i == 1 else n+i-1, i) for i in range(1, n)],
                            (13, n+n-1))
            self.check(actions, [], 0, vals[select[0]] - sum(vals[i] for i in select[1:]))

    def test_loop_carried_swap(self):
        x = graph((2, 1, 0), (3, 2), (5, 3, -37),
                  (25, 0, 1), (25, 0, 2), (25, 0, 3), (14, 1),
                  (23, 1), (24, 0, 0), (24, 1, 0), (24, 2, 0),
                  (5, 3, 1), (7, 4, 0, 3),
                  (25, 0, 1), (25, 1, 4), (25, 1, 2), (25, 1, 1), (15, 0, 2, 1),
                  (23, 2), (24, 0, 0), (13, 0))
        for n in range(65):
            self.check(x, [0]*n, n, -37 if n % 2 else n)

    def test_nested_loop(self):
        # For each input element replace it with its positive part using increments.
        x = graph((2, 1, 0), (25, 0, 1), (14, 1),
                  (23, 1), (24, 0, 0), (25, 1, 0), (15, 0, 4, 2),
                  (23, 2), (24, 0, 0), (5, 1, 1), (7, 2, 0, 1), (5, 3, 0),
                  (25, 0, 2), (25, 0, 3), (14, 3),
                  (23, 3), (24, 0, 0), (24, 1, 0), (1, 2), (18, 3, 2, 0),
                  (9, 4, 1, 3), (5, 5, 1), (6, 6, 1, 5),
                  (25, 0, 0), (25, 0, 1), (25, 1, 0), (25, 1, 6), (15, 4, 5, 3),
                  (23, 5), (24, 0, 0), (24, 1, 0), (1, 2), (19, 2, 0, 1),
                  (25, 0, 0), (14, 1), (23, 4), (3, 0), (13, 0))
        rng = random.Random(1802)
        for n in range(65):
            xs = [rng.randrange(-25, 26) for _ in range(n)]
            self.check(x, xs, 7, 7, after=[max(i, 0) for i in xs])

    def test_recursion(self):
        x = graph((3, 1), (12, 2, 7, 1), (13, 2),
                  (22, 7, 0), (23, 0), (24, 0, 0),
                  (25, 1, 0), (15, 0, 1, 2),
                  (23, 1), (5, 0, 1), (13, 0),
                  (23, 2), (24, 0, 0), (5, 1, 1), (7, 2, 0, 1),
                  (12, 3, 7, 2), (8, 4, 0, 3), (13, 4))
        for i in range(13):
            self.check(x, [], i, math.factorial(i))
        self.check(x, [], 13, 0, rc=6)
        self.check(x, [], 17, 0, rc=7)

    def test_transactions(self):
        for a in [-2**31, -1, 0, 1, 2**31-1]:
            for b in [-2**31, -1, 0, 1, 2**31-1]:
                for op, value in [(6, a+b), (7, a-b), (8, a*b), (9, int(a < b)),
                                  (10, int(a == b)), (20, int(a/(b or 1))),
                                  (21, a-int(a/(b or 1))*b)]:
                    x = graph((3, 1), (5, 2, 0), (18, 3, 0, 2), (4, 3), (19, 0, 2, 1),
                              (op, 4, 1, 3), (13, 4))
                    if op >= 20 and not b:
                        self.check(x, [b], a, 0, rc=9)
                    elif not -2**31 <= value < 2**31:
                        self.check(x, [b], a, 0, rc=6)
                    else:
                        self.check(x, [b], a, value, after=[a], new=b)

    def test_faults(self):
        x = [(5, 1, 1), (4, 1), (16, 2, 1, 2), (5, 3, 0), (3, 4)]
        self.check(graph(*x, (17, 2), (18, 5, 2, 3), (13, 5)), [], 8, 0, rc=2)
        self.check(graph(*x, (17, 0), (13, 4)), [], 8, 0, rc=3)
        self.check(graph(*x, (5, 5, 256), (19, 2, 3, 5), (13, 4)), [], 8, 0, rc=4)
        self.check(graph(*x, (25, 0, 0), (14, 0)), [], 8, 0, rc=8)
        self.check(graph((25, 0, 0), (14, 0)), [], 8, 0, rc=5)


if __name__ == "__main__":
    unittest.main()
