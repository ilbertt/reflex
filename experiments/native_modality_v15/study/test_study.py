import unittest
from .oracle import GOALS, PLANS, fold, interventions, step, validate


class StudyTests(unittest.TestCase):
    def test_freeze(self):
        validate()

    def test_signed_and_gated(self):
        plan = [1, 0, 1, 0, 1]
        self.assertEqual(step(plan, [3, -6, 2], 5), -4)
        self.assertEqual(step(plan, [2**31-1, -6, 0], 5), 5)
        with self.assertRaises(OverflowError):
            step(plan, [2**31-1, -6, 1], 5)
        with self.assertRaises(OverflowError):
            fold([2, 1, 0, 1, 0], [[46341, 46341, 0]])
        with self.assertRaises(OverflowError):
            fold([0, 0, 0, 1, 0], [[2**31-1, 0, 1], [1, 0, 1]])

    def test_interventions(self):
        for g in GOALS:
            for p in PLANS:
                self.assertTrue(interventions(p, g)["full"])
        self.assertEqual(interventions([2, 0, 0, 1, 2], GOALS[0]),
                         dict(objects=False, gate=True, binding=False, objects_and_binding=False, full=True))

from .report import paired, outcomes
from .run import plan, judge


class Dialog:
    def __init__(self):
        self.transcript = []
        self.evals = 0

    def request(self, text):
        self.transcript.append(dict(ns=len(self.transcript)*1000000))
        if text == "/stats":
            return [f"STATS15 1 4 {self.evals} 2 80","DONE 0"]
        if text == "/plan request":
            return ["PROPOSE 0 0 0 1 1","ASK15 5 7 0 9","DONE 0"]
        if text == "/reply 9":
            self.evals += 1
            return ["PROPOSE 2 0 0 1 1","OFFER 2 0 0 1 1","DONE 0"]
        if text == "/keep":
            return ["LIVE 2 0 0 1 1","DONE 0"]
        if text.startswith("/score "):
            a,b,c,v = map(int,text.split()[1:])
            return [f"OUT15 0 {v+a*b if c else v}","DONE 0"]
        raise AssertionError(text)


class ReplayTests(unittest.TestCase):
    def test_judge(self):
        t = Dialog()
        g = GOALS[0]
        record = plan(t, 4, "request", g["plan"])
        judge(t, 4, g, record)
        self.assertEqual(record["status"],"correct")
        self.assertEqual(record["answers"],1)
        self.assertFalse(record["first_correct"])
        self.assertTrue(record["consistent"])

    def test_pairs(self):
        a = [dict(id=g["id"],wording=w,status="correct") for w in range(2) for g in GOALS]
        b = [dict(r,status="abstain") for r in a]
        self.assertEqual(paired(a,b)["p_two_sided"],2/256)
        self.assertEqual(paired(a,a)["p_two_sided"],1)
        self.assertEqual(outcomes(b)["precision"],None)


class FixedProbeTests(unittest.TestCase):
    def test_probe_resolution(self):
        # Independent caution about how much information the replies carry.
        probes = [(7,3,1,11), (-5,2,0,-4), (2,-6,2,3)]
        for n in (2,3):
            values = {tuple(step(p,q[:3],q[3]) for q in probes[:n]) for p in PLANS}
            self.assertEqual(len(values),18)
