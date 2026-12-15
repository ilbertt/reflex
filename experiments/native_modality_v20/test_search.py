import unittest
from .search import ARITIES, space, prior, pool, micro_space, micro_enumerate, run

class TestSearch(unittest.TestCase):
    def test_space_and_prior(self):
        sp = space()
        self.assertEqual(len(sp), 21600)
        self.assertEqual(len(set(sp)), 21600)
        self.assertEqual(sp, sorted(sp))
        n = 1
        for a in ARITIES:
            n *= a
        self.assertEqual(n, 21600)
        self.assertEqual(sp[0], (0, 0, 0, 0, 0, 0, 0, 0))
        self.assertEqual(sp[-1], (2, 3, 4, 4, 2, 2, 3, 1))
        z = sp[0]
        self.assertAlmostEqual(prior(z), 1.0)
        self.assertGreater(prior(z), prior((1, 0, 0, 0, 0, 0, 0, 0)))
        self.assertGreater(prior((1, 0, 0, 0, 0, 0, 0, 0)), prior(sp[-1]))

    def test_pool_stable_stratified(self):
        a, b, c = pool(1, 512), pool(1, 512), pool(2, 512)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len(a), 512)
        sp = space()
        self.assertTrue(set(a).issubset(set(sp)))
        low = sorted(sp, key=lambda v: (sum(v), v))
        self.assertEqual(a[:256], low[:256])
        self.assertTrue(any(sum(v) > sum(low[255]) for v in a[256:]))
        self.assertEqual(pool(9, 0), [])

    def test_micro_exhaustive(self):
        m = micro_space()
        self.assertEqual(len(m), 256)
        self.assertEqual(m, sorted(set(m)))
        self.assertTrue(all(x < 2 for v in m for x in v))
        def ev(v):
            return {"passcount": 0, "total": 2, "signature": list(v), "valid": True}
        r = micro_enumerate(ev)
        self.assertEqual(len(r["attempts"]), 256)
        self.assertEqual({tuple(a["v"]) for a in r["attempts"]}, set(m))
        self.assertTrue(r["exhausted"])
        self.assertEqual(r["expanded"], 0)
        self.assertEqual(r["proposed"], 256)

    def test_budget_same_across_variants(self):
        c = space()[:12]
        def ev(v):
            return {"passcount": 8, "total": 8, "signature": [1], "valid": True}
        for fb, dy in ((False, False), (True, False), (False, True), (True, True)):
            r = run(c, [0.0] * 12, ev, feedback=fb, budget=7, dynamic=dy, wall=30.0)
            self.assertEqual(len(r["attempts"]), 7)
            self.assertEqual(set(r), {"attempts", "expanded", "proposed", "seconds", "exhausted"})
            self.assertLessEqual(r["attempts"][-1]["seconds"], r["seconds"])
        r = run(c[:3], [1, 0, 0], ev, budget=2, wall=30.0)
        self.assertEqual(len(r["attempts"]), 2)
        self.assertFalse(r["exhausted"])
        self.assertEqual(r["expanded"], 0)
        r = run(c[:3], [1, 0, 0], ev, budget=3, wall=30.0)
        self.assertTrue(r["exhausted"])
        r = run(c[:3], [1, 0, 0], ev, budget=5, wall=0.0)
        self.assertEqual(r["attempts"], [])
        self.assertFalse(r["exhausted"])

    def test_feedback_reorders_does_not_prune(self):
        c = [
            (2, 0, 0, 0, 0, 0, 0, 0), (0, 0, 0, 1, 0, 0, 0, 0),
            (0, 0, 1, 0, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0, 0, 0),
            (0, 0, 0, 0, 0, 0, 0, 0), (1, 0, 0, 0, 0, 0, 0, 0),
        ]
        scores = [5, 1, 1, 1, 0, 0]
        def ev(v):
            return {"passcount": 1 if v[0] == 2 else 0, "total": 3,
                    "signature": list(v), "valid": True}
        off = run(c, scores, ev, feedback=False, budget=6, wall=30.0)
        on = run(c, scores, ev, feedback=True, budget=6, wall=30.0)
        self.assertNotEqual([a["v"] for a in off["attempts"]], [a["v"] for a in on["attempts"]])
        self.assertEqual({tuple(a["v"]) for a in on["attempts"]}, set(c))
        self.assertEqual(on["expanded"], 0)
        self.assertEqual(on["proposed"], 6)
        d1 = run(c, scores, ev, feedback=True, budget=4, wall=30.0)
        d2 = run(c, scores, ev, feedback=True, budget=4, wall=30.0)
        self.assertEqual([a["v"] for a in d1["attempts"]], [a["v"] for a in d2["attempts"]])

    def test_dynamic_neighbors_and_sound_drops(self):
        def ev(v):
            return {"passcount": 0, "total": 1, "signature": list(v), "valid": True}
        r = run([(0, 0, 0, 0, 0, 0, 0, 0)], [1.0], ev, budget=1, dynamic=True, wall=30.0)
        self.assertEqual(r["expanded"], 21)
        self.assertEqual(r["proposed"], 22)
        self.assertEqual(len(r["attempts"]), 1)
        self.assertFalse(r["exhausted"])
        r = run([(0, 0, 0, 0, 0, 0, 0, 0)], [1.0], ev, budget=2, dynamic=True, wall=30.0)
        self.assertNotEqual(tuple(r["attempts"][1]["v"]), (0, 0, 0, 0, 0, 0, 0, 0))
        c = [(0, 0, 0, 0, 0, 0, 0, 0), (1, 1, 1, 1, 1, 1, 1, 1)]
        closed = run(c, [1.0, 0.0], ev, feedback=True, budget=2, dynamic=False, wall=30.0)
        self.assertTrue(all(tuple(a["v"]) in set(c) for a in closed["attempts"]))
        bad = run([(9, 0, 0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0, 0, 0),
                   (0, 0, 0, 0, 0, 0, 0, 0)], [3, 1, 9], ev, budget=5)
        self.assertEqual(bad["proposed"], 1)
        self.assertEqual(bad["attempts"][0]["v"], [0, 0, 0, 0, 0, 0, 0, 0])

if __name__ == "__main__":
    unittest.main()
