"""Run with random tensors on Boat. No pretrained download or inference."""
import unittest
import torch

from .learn import Decoder, skeleton, STOP, shift, propose, diagnostic, choose, materialize


class StructureTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(18)
        self.model = Decoder(12,list(range(32)),True,d=16)
        self.x = torch.randn(1,8,12)
        self.valid = torch.ones(1,8,dtype=torch.bool)
        self.rows = [[22,0,1,0,0,0],[23,0,0,0,0,0],[24,0,1,0,0,0],[2,1,0,0,0,0],
                     [6,2,1,1,0,0],[13,2,0,0,0,0]]
        self.ctx = self.model.context(self.x,self.valid)
        self.plan = torch.tensor([skeleton(self.rows,True)+[STOP]])

    def test_skeleton_and_padding(self):
        self.assertEqual(self.plan[0,4].tolist(),[26,2,1,1,0,0])
        base = self.model.finish(self.ctx,self.plan)
        larger = torch.cat([self.plan,torch.zeros_like(self.plan)],1)
        torch.testing.assert_close(base,self.model.finish(self.ctx,larger)[:,:7])
        self.assertEqual(base[0,0].argmax().item(),22)
        self.assertLess(base[0,4,22].item(),-1e8)
        altered = self.plan.clone()
        altered[0,4,1] = 9
        a,z,_ = self.model.predict(self.ctx,shift(self.plan))
        b,_,_ = self.model.predict(self.ctx,shift(altered))
        torch.testing.assert_close(a[:,:5],b[:,:5])
        self.assertEqual(len(materialize(self.model,z,choose(a,True),True)[0]),7)

    def test_gradients_and_edits(self):
        loss = self.model.loss(self.x,self.valid,self.plan,torch.tensor([self.rows+[STOP]]),
                               torch.ones(1,7,dtype=torch.bool))
        loss.backward()
        for module in (self.model.prompt,self.model.op,self.model.fill,self.model.fields[-1]):
            self.assertGreater(float(module.weight.grad.norm()),0.)
        new,command = propose(self.model,self.ctx,dict(actions=self.rows,errors=[]),set())
        self.assertIn(command[0],(27,29))
        self.assertNotEqual(new,self.rows)
        predicted,oracle = diagnostic(self.model,self.x,self.valid,self.rows)
        self.assertEqual(len(predicted),7)
        self.assertIn(oracle[4][0],(6,7,8,9,10,20,21))
