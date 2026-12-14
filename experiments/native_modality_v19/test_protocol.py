"""Protocol invariants. Run on Boat with the normal v18.1 C compiler."""
from pathlib import Path
import tempfile
import unittest

from reflex.graph import lower
from ..native_modality_v18.bench import simple, block, branch
from .record import coverage, engines, transitions
from .judge import paired, select


class Protocol(unittest.TestCase):
    def test_blind_selection(self):
        # A later candidate's hidden score cannot overrule a public survivor.
        a = dict(correct=False, public=True, cumulative_seconds=.6, passes=3, calls=3)
        b = dict(correct=True, public=True, cumulative_seconds=.9, passes=5, calls=6)
        panel = dict(checks=[a,b])
        self.assertTrue(select(panel)['wrong'])
        self.assertTrue(select(panel,seconds=.5)['abstain'])
        self.assertEqual(select(panel)['selected'], 0)
        a['public']=False
        self.assertTrue(select(panel,cap=1)['abstain'])
        self.assertTrue(select(panel)['correct'])
        self.assertTrue(select(dict(checks=[]))['abstain'])

    def test_units(self):
        a,b = dict(x=True,y=False,z=True),dict(x=False,y=True,z=True)
        test=paired(a,b,samples=200)
        self.assertEqual((test['wins'],test['losses'],test['n']),(1,1,3))
        self.assertEqual(test['exact_two_sided'],1.)
        self.assertEqual(paired(a,a,samples=200)['interval95'],[0.,0.])

    def test_monitor(self):
        with tempfile.TemporaryDirectory() as work:
            run, trace, tape = engines(Path(work))
            def observe(program, xs, s):
                actions = [list(row)+[0]*(6-len(row)) for row in program]
                code = lower(actions)
                got = trace(code, xs, s)
                self.assertEqual(got,run(code, xs, s))
                return got, list(transitions(tape,got,code,coverage(actions,code)))
            decision = simple((2,1,0), *branch(1,(1,),(2,0)),
                              *block(1),(5,0,9),(13,0),
                              *block(2,1),(5,1,0),(5,2,7),(19,0,1,2),(4,2),(13,2))
            yes,a = observe(decision,[5],3)
            no,b = observe(decision,[],3)
            self.assertEqual(yes[:4],(0,7,7,[7]))
            self.assertEqual(no[:4],(0,9,3,[]))
            self.assertFalse(a[0]['zero'])
            self.assertTrue(b[0]['zero'])
            self.assertEqual(a[-1]['writes'],[[0,1,0,5,7]])
            self.assertEqual(a[-1]['state'],[3,7])
            self.assertTrue(a[-1]['terminated'])
            fault,c=observe(simple((3,1),(5,2,1),(6,3,1,2),(13,3)),[],2**31-1)
            self.assertEqual(fault[:4],(6,0,2**31-1,[]))
            self.assertEqual(c[-1]['fault'],6)
