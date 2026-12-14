import unittest
from .score import score,Reject,parse,Machine
from .oracle import GOALS,PROGRAMS,cases


class StudyTests(unittest.TestCase):
    def test_domain(self):
        self.assertEqual(len(GOALS),8)
        self.assertEqual({g['id'] for g in GOALS},set(PROGRAMS))
        self.assertEqual(len({s for g in GOALS for s in g['prompts']}),16)
        for goal in PROGRAMS:
            caseset=list(cases(goal))
            self.assertEqual(len(caseset),64)
            self.assertIn([], [x for x,s in caseset])
            self.assertEqual(max(len(x) for x,s in caseset),64)

    def test_comprehensions_and_state(self):
        self.assertEqual(Machine([3,5,4],7).block(parse(
            'def f(xs,state): return sum(x>y for i,x in enumerate(xs) for y in xs[i+1:]),state')), (1,7))
        self.assertEqual(Machine([-7,3],2).block(parse(
            'def f(xs,state):\n v = state\n for x in xs:\n  v += x\n return v,v')),(-2,-2))
        self.assertEqual(Machine([1,0,4],2).block(parse(
            'def f(xs,state): return len([n for n in xs if n<=0]),state')), (1,2))
        self.assertEqual(Machine([10,0],4).block(parse(
            'def f(xs,state): return xs.count(10),state')), (1,4))

    def test_faults(self):
        for body in ['import sys','return open(1),state','return xs.__class__,0',
                     'return 1 << 2, state','return (100**9999), state',
                     'return [0]*10000000,state','return 2**31,state',
                     'return sum(range(129)),state','while True:\n  x = 1',
                     'return [x for x in range(64) for y in range(64)],state',
                     'return unknown(xs),state','return True,state']:
            with self.subTest(body=body):
                with self.assertRaises(Reject):
                    Machine([2,4],6).block(parse('def f(xs,state):\n '+body))

    def test_verdicts(self):
        for body,want in [('0,state','wrong'),('xs[1],state','runtime_error'),
                          ('bad(),state','unsupported:builtin')]:
            data=dict(text='def f(xs,state): return '+body,redacted=False)
            self.assertEqual(score(data,'wallet')['status'],want)

if __name__=='__main__':unittest.main()
