"""Boat-only checks. Exercise both Python and resident graph lowerings."""
from itertools import chain, product
import os
from pathlib import Path
import tempfile
import unittest

from reflex.graph import lower
from reflex.regions import ARITIES, build, edit, transaction
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v19.guest.test_lower import compile_subset


MIN, MAX = -(1 << 31), (1 << 31) - 1
START = (0,) * 8


def rows(*records):
    return [list(row) + [0]*(6-len(row)) for row in records]


def pack(graph):
    return list(chain.from_iterable(graph))


class Regions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.run_vm = staticmethod(engines(Path(work.name))[0])
        cls.guest = staticmethod(compile_subset(Path(work.name)))

    def check(self, graph, xs, state, expected):
        for code in (lower(graph), self.guest(graph)):
            self.assertIsNotNone(code)
            result = self.run_vm(code, xs, state)
            self.assertEqual(result[:4], (*expected, xs))
            self.assertLessEqual(result[4], 4096)

    def test_composition(self):
        v = edit(START, [[0, 1], [1, 1], [2, 1], [3, 3], [4, 1],
                         [5, 1], [6, 3], [7, 1]])
        self.assertEqual(START, (0,) * 8)
        # a = 5, -4. b = 5, 1. Clamp -3 at the original 9.
        self.check(build(v), [2, -1, 3, 0, MAX], 9, (0, 9, 9))
        # a = 5, 14. b = 5, 19. Square 33 with the shared callee.
        v = edit(v, [[0, 2], [4, 0], [6, 2]])
        self.check(build(v), [2, -1, 3, 0, MAX], 9, (0, 1089, 1089))
        self.check(build(v), [], 9, (0, 1, 1))

    def test_cut_join(self):
        g = build(START)
        # Cut before the load, forcing transfer of a live reference and scalars.
        i = next(i for i, row in enumerate(g) if row[0] == 18)
        split = transaction(g, [[31, i, 17]])
        self.check(split, [1, 2], 7, (0, 3, 7))
        jump = next(i for i, row in enumerate(split) if row[:2] == [14, 17])
        self.assertEqual(transaction(split, [[32, jump]]), g)
        # Parameter 0 becomes caller 1. Rename the successor's own definition 1.
        graph = rows((22, 0, 1), (23, 0), (24, 0, 1), (2, 1, 0), (25, 0, 1),
                     (14, 1), (23, 1), (24, 0, 0), (6, 1, 0, 0), (13, 1))
        self.check(transaction(graph, [[32, 5]]), [1, 2], 7, (0, 4, 7))

    def test_splice_rollback(self):
        g = build(START)
        initial = pack(g)
        self.assertEqual(transaction([], [[30, 0, 0, *initial]]), g)
        steps = [[30, len(g)-1, 0, 4, 0, 0, 0, 0, 0], [29, 4, 2, 2]]
        events = []

        def accept(graph, code):
            graph.clear()  # A verifier cannot mutate the pending graph.
            return self.run_vm(code, [3, 4], 11)[:3] == (0, 9, 9)

        candidate = transaction(g, steps, verify=accept, checkpoint=events.append)
        self.assertEqual(events, ["construct", "replace", "rebind", "lower", "verify"])
        self.check(candidate, [1, 2], 7, (0, 5, 5))
        self.assertEqual(transaction(candidate, [[30, len(g)-1, 1], [29, 4, 2, 0]]), g)
        for stage in events:
            def interrupt(event):
                if event == stage:
                    raise InterruptedError(event)
            with self.assertRaises(InterruptedError):
                transaction(g, steps, verify=accept, checkpoint=interrupt)
            self.assertEqual(pack(g), initial)
        with self.assertRaises(ValueError):
            transaction(g, steps, verify=lambda *_: False)
        self.assertEqual(pack(g), initial)
        self.check(g, [1, 2], 7, (0, 3, 7))

    def test_replace_callee(self):
        original = build(edit(START, [[6, 2]]))
        double = rows((23, 0), (24, 0, 0), (6, 1, 0, 0), (13, 1))
        changed = transaction(original, [[33, 1, *pack(double)]])
        self.assertEqual(changed[:-4], original[:-4])
        self.check(changed, [1, 2], 7, (0, 6, 7))
        self.check(original, [1, 2], 7, (0, 9, 7))
        recursive = rows((23, 0), (24, 0, 0), (12, 1, 1, 0), (13, 1))
        self.check(transaction(original, [[33, 1, *pack(recursive)]]), [], 7, (7, 0, 7))

    def test_arithmetic_effects(self):
        # Summing in unbounded precision would give MAX. The second add traps.
        saving = build(edit(START, [[7, 1]]))
        self.check(saving, [MAX, 1, -1], -7, (6, 0, -7))
        self.check(build(edit(START, [[6, 1]])), [MIN], 8, (6, 0, 8))
        # For representable intermediates (a + x) - x == a, but not at MAX.
        identity = rows((22, 0, 1), (23, 0), (24, 0, 1), (3, 1), (13, 1))
        sequence = rows((5, 2, 1), (6, 3, 1, 2), (7, 4, 3, 2), (13, 4))
        changed = transaction(identity, [[30, 4, 1, *pack(sequence)]])
        for graph in (identity, changed):
            self.check(graph, [], 5, (0, 5, 5))
        self.check(identity, [], MAX, (0, MAX, MAX))
        self.check(changed, [], MAX, (6, 0, MAX))
        # A write through an alias and a scalar update both roll back on fault.
        aliases = rows((22, 0, 1), (23, 0), (24, 0, 1), (11, 1, 0), (5, 2, 0),
                       (5, 3, 8), (19, 1, 2, 3), (4, 3), (18, 4, 0, 3), (13, 4))
        self.check(aliases, [1], 9, (4, 0, 9))
        ok = transaction(aliases, [[29, 8, 3, 2]])
        self.assertEqual(self.run_vm(lower(ok), [1], 9)[:4], (0, 8, 8, [8]))

    def test_invalid_transactions(self):
        g = build(START)
        for commands in ([[31, 4, 1]], [[30, 0, len(g)]], [[30, 2, 1, 23]],
                         [[29, 2, 2, 0]], [[33, 1]], [[32, 0]], [[31, 0, 26]],
                         [[29, 3, 1, 32]], [[30, 1, 0, *pack(g), *pack(g), *pack(g)]]):
            with self.assertRaises(ValueError):
                transaction(g, commands)
        for commands in ([[8, 1]], [[5, 3]], [[-1, 0]], [[0, True]], [[1, 0]]*97):
            with self.assertRaises(ValueError):
                edit(START, commands)

    def test_resident_equivalence(self):
        full = os.getenv("REFLEX_R20_FULL") == "1"
        count = maximum = 0
        for i, vector in enumerate(product(*(range(n) for n in ARITIES))):
            if not full and i % 109:
                continue
            graph = build(vector)
            maximum = max(maximum, len(graph))
            host, guest = lower(graph), self.guest(graph)
            self.assertIsNotNone(guest, vector)
            for xs, s in (([3, -2, 7, 0, -8], 7), ([MAX, MIN], -1), ([0]*64, 0)):
                a, b = [self.run_vm(code, xs, s) for code in (host, guest)]
                self.assertEqual(a[:4], b[:4], vector)
                self.assertLessEqual(max(a[4], b[4]), 4096, vector)
            count += 1
        if full:
            self.assertEqual(count, 21600)
        print("region differential", count, "max graph rows", maximum)


if __name__ == "__main__":
    unittest.main()
