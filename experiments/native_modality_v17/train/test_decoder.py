"""Tiny random HF model. No downloaded weights, external services or GPU required."""
import types
import unittest

import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
from .decoder import adapt,finish,Native,ROLES,DOMAINS,OFFSET


class TestDecoder(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        config=Qwen2Config(hidden_size=64,intermediate_size=128,num_hidden_layers=2,
                           num_attention_heads=4,num_key_value_heads=2,vocab_size=128,
                           attention_dropout=0.,max_position_embeddings=256)
        config._attn_implementation='sdpa'
        self.model=Qwen2ForCausalLM(config).requires_grad_(False).eval()
        self.ids=torch.tensor([[7,2,3,6,9],[8,9,6,0,0]])
        self.mask=self.ids.ne(0)
        out=self.model.model(input_ids=self.ids,attention_mask=self.mask.long(),
                             output_hidden_states=True,use_cache=False)
        self.x=out.hidden_states[-2]
        self.last=out.last_hidden_state
        self.gold=torch.tensor([[[2,1,0,0],[13,1,0,0],[0,0,0,0]],
                                [[5,3,-7,0],[13,3,0,0],[0,0,0,0]]])

    def test_exact_frozen_prefix(self):
        # Re-evaluating the final block from the cached residual is equivalent.
        for adapt_flag in (False,True,False):
            adapt(self.model,adapt_flag)
            actual=finish(self.model,self.x,self.mask)
            torch.testing.assert_close(actual[self.mask],self.last[self.mask],atol=1e-5,rtol=1e-4)

    def test_domain_and_pointer_condition(self):
        model=Native(self.model,d=32)
        z=torch.randn((len(ROLES),32))
        logits=model.pointers(z,torch.arange(len(ROLES)))
        for i,roles in enumerate(ROLES):
            for j,role in enumerate(roles):
                valid=set(torch.where(logits[i,j]>-10000)[0].tolist())
                self.assertEqual(valid,{a+OFFSET for a in DOMAINS[role]})

    def test_causal(self):
        model=Native(self.model,d=32)
        p=self.gold[:,:-1].clone()
        z=model.decode_prefix(self.x,self.mask,p,1.)
        p[:,1,:]=torch.tensor([5,12,17,0])
        b=model.decode_prefix(self.x,self.mask,p,1.)
        torch.testing.assert_close(z[:,:2],b[:,:2])
        self.assertGreater((z[:,2]-b[:,2]).abs().max().item(),0.01)

    def test_update_and_native_transport(self):
        from .run import native_predict
        adapt(self.model,True)
        network=Native(self.model,distill=True,d=32)
        teacher=torch.randn((2,3,64))
        loss=network.loss(self.x,self.mask,self.gold,torch.ones((2,3),dtype=torch.bool),1.,teacher)
        loss.backward()
        delta=self.model.model.layers[-1].self_attn.q_proj
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(delta.right.grad.norm().item(),0)
        self.assertIsNone(delta.base.weight.grad)
        self.assertIsNone(self.model.lm_head.weight.grad)
        self.assertGreater(network.operations.weight.grad.norm().item(),0)
        self.assertGreater(network.teacher_proj.weight.grad.norm().item(),0)
        items=[dict(id=str(i),rows=rows[:2]) for i,rows in enumerate(self.gold.tolist())]
        stub=types.SimpleNamespace(decode=None,batch_decode=None)
        with torch.no_grad():network.op.bias[0]=1e4
        records,stats=native_predict(network,self.x,self.mask,items,1.,2,stub)
        self.assertEqual(len(records),2)
        self.assertEqual(records[0]['free'],[[],[]])
        self.assertEqual(stats['batched_steps'],1)
        for key in ('lm_head_calls','text_decodes','generate_calls'):
            self.assertEqual(stats[key],0)


if __name__=='__main__':unittest.main()
