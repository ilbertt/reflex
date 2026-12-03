import unittest
from . import graph_study as g, suite, discriminate

class GraphControls(unittest.TestCase):
    def test_graph_layout_representability(self):
        for mode in g.MODES:
            layout,arrays=g.training(mode)
            self.assertLessEqual(sum(n for _,n in layout),160)
            self.assertEqual(len(arrays[0]),142)
        for c in suite.cases("train")[::8]:
            w=suite.setup(c,suite.reference_library())
            program=suite.teacher(c,"typed",world=w)
            parts=g.groups(program,True)
            suite.apply(w,[p for k in sorted(parts) for p in parts[k]])
            self.assertTrue(suite.verify(c,w)["success"])
    def test_unseen_pair_oracle(self):
        for c in suite.cases("test"):
            if c.cohort=="cross_capability":
                fixture=discriminate.boundary_fixture(c)
                self.assertTrue(discriminate.execute(c,{},suite.teacher(c),fixture))
                self.assertFalse(discriminate.execute(c,{},[],fixture))
