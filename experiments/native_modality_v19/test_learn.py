"""Random tensor contracts for Boat. No pretrained downloads or model fit."""
import unittest
import torch

from .live import observations, number, original_ids
from .learn import Live, tapes, shift, generate, diagnose, permutation


class LiveTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.x=torch.randn(2,7,12)
        self.valid=torch.ones(2,7,dtype=torch.bool)
        self.graph=[[22,0,1,0,0,0],[23,0,0,0,0,0],[24,12,1,0,0,0],
                    [2,17,12,0,0,0],[3,25,0,0,0,0],[6,3,17,25,0,0],[13,3,0,0,0,0]]
        self.tasks=[dict(id='x',actions=self.graph),dict(id='y',actions=self.graph[:-2]+[[13,25,0,0,0,0]])]
        self.effects={'x':[0]*7,'y':[1]*6}

    def test_metadata(self):
        meta=observations(self.graph[:-1])
        self.assertEqual(meta['dominators'][0]['region'],['input'])
        self.assertEqual(meta['dominators'][-1]['inputs'],[[2,3],[3,4]])
        self.assertEqual(meta['dominators'][-1]['type'],0)
        self.assertFalse(observations(self.graph)['dominators'])
        loop=self.graph[:3]+[[25,0,12,0,0,0],[14,0,0,0,0,0]]
        self.assertTrue(observations(loop)['edges'][0]['loop_carried'])
        self.assertEqual(observations(loop)['edges'][0]['parameters'],[2])
        rows,tables=number(self.graph)
        self.assertEqual(rows[5],[6,3,1,2,0,0])
        self.assertEqual([original_ids(r,t) for r,t in zip(rows,tables)],self.graph)

    def test_gradients(self):
        for arm in ('v18','categorical','combined'):
            model=Live(12,list(range(32)),arm,d=16)
            data=tapes(self.tasks,model.live,self.effects,'cpu')
            loss=model.loss19(self.x,self.valid,*data)
            self.assertLess(float(loss.detach()),100)
            loss.backward()
            names=['op','prompt']+(['queries','keys','effect'] if model.point else [])
            for k in names:
                self.assertGreater(float(getattr(model,k).weight.grad.norm()),0.)
            records=[{},{}]
            diagnose(model,self.x,self.valid,self.tasks,records,self.effects)
            self.assertEqual(len(records[0]['teacher_op']),8)
            self.assertEqual(records[0]['teacher_op'][3][0],2)

    def test_scope_and_permutation(self):
        model=Live(12,list(range(32)),'pointer',d=16)
        rows,_,at,kinds,_=tapes(self.tasks,True,self.effects,'cpu')
        _,z,_=model.predict(model.context(self.x,self.valid),shift(rows))
        bank=model.objects(z,rows)
        a=model.fields_live(z,rows[:,:,0],bank,at,kinds)
        self.assertLess(a[0,5,1,0],-1e8) # input array cannot be added
        self.assertGreater(a[0,5,1,1],-1e8)
        self.assertLess(a[0,5,1,3],-1e8) # current result cannot source itself
        order=torch.tensor(permutation()[0])
        b=model.fields_live(z,rows[:,:,0],bank,at[:,:,order],kinds[:,:,order])
        torch.testing.assert_close(a[0,5,1,order],b[0,5,1])
        later=bank.clone()
        later[:,5:]+=100
        c=model.fields_live(z,rows[:,:,0],later,at,kinds)
        torch.testing.assert_close(a[:,:6],c[:,:6])

    def test_batched_stopping(self):
        model=Live(12,list(range(32)),'pointer',d=16)
        with torch.no_grad():
            model.op.bias[0]=100.
        for r in generate(model,self.x,self.valid):
            self.assertTrue(r['stopped'])
            self.assertEqual(r['passes'],1)
            self.assertEqual(r['actions'],[])
