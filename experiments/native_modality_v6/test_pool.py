import unittest
from . import suite
from .schedule_abi import PolicyDevice,A,TYPE,STALE

class PoolSafetyTests(unittest.TestCase):
    def test_exact_oracles_and_negative_controls(self):
        for c in suite.cases("train")+suite.cases("test"):
            gold=suite.teacher(c)
            self.assertTrue(suite.check(c,gold)["success"],c.id)
            self.assertFalse(suite.check(c,[])["success"],c.id)
            wrong=[p for p in gold if p[0]!=A.BIND]+[]
            self.assertFalse(suite.check(c,wrong)["success"],c.id)
        held={c.law for c in suite.cases("test") if c.cohort=="unseen_combination"}
        self.assertFalse(held&{c.law for c in suite.cases("train")})

    def test_relocation_and_rollback(self):
        c=suite.cases("live")[0];w=suite.setup(c)
        for p in suite.teacher(c):self.assertEqual(w.step(p)[0],0)
        data=w.dump();self.assertEqual(PolicyDevice.load(data).dump(),data)
        self.assertEqual(w.step((A.BEGIN,0)),(STALE,))
        self.assertEqual(w.step((A.BEGIN,1)),(0,))
        self.assertNotEqual(w.step((A.ADD,4,0,0))[0],0)
        self.assertNotEqual(w.step((A.COMMIT,))[0],0)
        self.assertEqual(w.dump(),data)
        self.assertNotEqual(w.step("rm")[0],0)
