import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from ..native_modality_v17.corpus.build import engines
from .interventions import analyze, audit


class Ladder(unittest.TestCase):
    def test_overflow_and_audit(self):
        with TemporaryDirectory() as d:
            vm=engines(Path(d))[0]
            gold=[[22,0,1,0,0,0],[23,0,0,0,0,0],[24,0,1,0,0,0],
                  [3,1,0,0,0,0],[5,2,1,0,0,0],[6,3,1,2,0,0],[13,3,0,0,0,0]]
            task=dict(id='a',words=['a','b','c','d'],actions=gold,cohort='A',family='scalar',
                      public=[[[1],0,1,0]],hidden=[[[],2147483647,None,2147483647]])
            before=copy.deepcopy(task)
            bad=copy.deepcopy(gold)
            bad[5][3]=1
            result=analyze(vm,[task],{'a':dict(actions=bad,stopped=True)})['a']
            self.assertEqual(task,before)
            self.assertTrue(result['validity'])
            self.assertFalse(result['public']['raw']['ok'])
            self.assertTrue(result['hidden']['witness']['ok'])
            self.assertTrue(result['public']['producer']['ok'])
            self.assertEqual(result['divergence']['kind'],'behavior')
            self.assertEqual(result['divergence']['index'],6)
            flags=audit([dict(id='b',request='A',actions=gold,family='scalar')],[task])
            self.assertTrue(all(flags['a'].values()))
            for rows in ([[999]],[],gold):
                result=analyze(vm,[task],{'a':dict(actions=rows,stopped=False)})['a']
                self.assertFalse(result['public']['raw']['ok'])
                self.assertTrue(result['public']['witness']['ok'])
