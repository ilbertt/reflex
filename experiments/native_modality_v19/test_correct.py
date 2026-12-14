"""Boat-only random-tensor checks. The production correction fit needs CUDA."""
from pathlib import Path
import tempfile
import unittest

import torch

from reflex.graph import edit
from . import correct as c
from ..native_modality_v17.corpus.build import engines


def constant(k):
    return c.candidate([[22,0,1,0,0,0],[23,0,0,0,0,0],[24,0,1,0,0,0],
                        [5,1,k,0,0,0],[13,1,0,0,0,0]])


class Correction(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.run = engines(Path(work.name))[0]
        self.public = [[[i],i,0,2,i,[i]] for i in range(3)]
        self.seeds = [constant(k) for k in (1,3,4,2)]
        for row in self.seeds:
            row.update(seconds=.002,passes=6)
        self.train = [dict(id="train",request="two",actions=constant(2)['actions'],
                           public=self.public,hidden=self.public*13+self.public[:1],split='train')]
        self.base = self.seeds[0]
        self.obs = c.outcomes(self.base,self.public,self.run)
        x = c.encode("two",self.base,self.public,self.obs,self.seeds)
        torch.manual_seed(19)
        self.model = c.network(len(x[0]))

    def test_numeric(self):
        for before in [constant(3)['actions'],constant(2)['actions'][:-1],
                       constant(2)['actions']+[[13,1,0,0,0,0]]]:
            target = constant(2)['actions']
            self.assertEqual(edit(before,c.direct_command(before,target)),target)
        self.assertNotEqual(c.feedback(self.public,self.obs),c.feedback(self.public,[]))
        self.assertNotEqual(c.feedback(self.public,self.obs),
                            c.feedback(self.public,c.outcomes(constant(2),self.public,self.run)))
        self.assertTrue(c.menu(self.base))
        for proposal in c.menu(self.base):
            self.assertEqual(edit(self.base['actions'],proposal['command']),proposal['actions'])

    def test_budgets(self):
        for arm in c.ARMS:
            calls = []
            def executor(rows,xs,state):
                self.assertIn([xs,state],[r[:2] for r in self.public])
                calls.append(state)
                return self.run(rows,xs,state)
            r = c.inference(arm,self.model,'two',self.seeds,self.train,self.public,executor)
            self.assertEqual(len(calls),r['public_calls'])
            self.assertLessEqual(len(calls),12)
            self.assertLessEqual(len(r['candidates']),4)
            self.assertEqual(r['candidates'][0]['actions'],self.base['actions'])
            if arm=='feedback':
                self.assertGreaterEqual(r['total_passes'],4*6+1)
                self.assertEqual(r['stop_reason'],'public_pass')
            for proposal in r['candidates']:
                if 'command' in proposal:
                    anchor=r['candidates'][proposal['parent']]
                    self.assertEqual(edit(anchor['actions'],proposal['command']),proposal['actions'])
        invalid = dict(self.base,stopped=False)
        r = c.inference('learned',self.model,'two',[invalid],[],self.public,self.run)
        self.assertFalse(r['candidates'][0]['stopped'])
        self.assertEqual(r['public_calls'],0)
        r = c.inference('feedback',self.model,'two',self.seeds,[],self.public,self.run,budget=.001)
        self.assertEqual(len(r['candidates']),1)
        self.assertEqual(r['stop_reason'],'deadline')

    def test_training_origin(self):
        generated = {'train':self.seeds}
        groups, record = c.training_rows(self.train,generated,self.run)
        self.assertTrue(groups)
        self.assertGreater(record['stats']['counts']['model_edit_groups'],0)
        self.assertGreater(record['stats']['counts']['synthetic_groups'],0)
        for xs,ys in groups:
            self.assertTrue(0<sum(ys)<len(xs))
            self.assertTrue(torch.isfinite(self.model(torch.tensor(xs))).all())
        with self.assertRaises(AssertionError):
            c.training_rows([dict(self.train[0],split='test')],generated,self.run)
