import unittest
from . import relational as r
from experiments.native_modality_v4 import corpus

class RegressionControls(unittest.TestCase):
    def test_exact_v4_laws_withheld(self):
        support=r.data("train")
        target=r.data("duplicate")
        self.assertEqual(len(target),8)
        self.assertFalse(set((e.key,e.order) for e in target)&set((e.key,e.order) for e in support))
        self.assertFalse({e.case.prompt for e in support}&{e.case.prompt for e in target})
        for e in target:
            for mem in (False,True):
                bank=dict(enumerate(r.helpers())) if mem else {}
                env=r.world(e,bank)
                self.assertFalse(r.judge(e,env))
                corpus.checked(env,r.code(e,mem))
                self.assertTrue(r.judge(e,env))
