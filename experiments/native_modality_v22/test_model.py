"""Boat checks with a tiny, random, offline transformer fixture."""
import unittest
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
from reflex.graph import lower
from reflex.regions import build
from ..native_modality_v21.generator_layout import relabel
from .model import attach,detach,Modality,emit,tapes,finish
from .representation import encode,decode,active


class Model(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(22)
        self.base=Qwen2ForCausalLM(Qwen2Config(vocab_size=100,hidden_size=64,intermediate_size=128,
                num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,
                max_position_embeddings=256)).eval().requires_grad_(False)
        ids=torch.randint(1,99,(2,9))
        self.m=torch.ones_like(ids,dtype=torch.bool)
        y=self.base.model(ids,attention_mask=self.m.long(),output_hidden_states=True,use_cache=False)
        self.x=y.hidden_states[-3]
        self.expected=y.last_hidden_state
        self.tasks=[dict(actions=build(v)) for v in ([0]*8,[1,2,3,4,1,2,2,1])]

    def test_roundtrip(self):
        for t in self.tasks:
            g=t['actions']
            for rep in ('R1','R2'):
                tape=encode(g,rep)
                self.assertEqual(tape,encode(relabel(g),rep))
                self.assertEqual(encode(decode(tape,rep),rep),tape)
                self.assertEqual(lower(decode(tape,rep)),lower(g))
                if rep=='R2':
                    self.assertTrue(all(a[1]==0 for a in tape if a[0] in (22,23)))
                    self.assertFalse(active(23,1,rep))
                    self.assertTrue(any(a[0]==14 and a[1]<0 for a in tape))
        with self.assertRaises(ValueError):
            decode([[22,0,1,0,0,0],[23,0,0,0,0,0],[13,0,0,0,0,0]],'R2')

    def test_consistent_trunk(self):
        torch.testing.assert_close(finish(self.base,self.x,self.m),self.expected,atol=1e-5,rtol=1e-4)
        attach(self.base)
        torch.testing.assert_close(finish(self.base,self.x,self.m),self.expected,atol=1e-5,rtol=1e-4)
        detach(self.base)

    def test_learning(self):
        for rep in ('R1','R2'):
            attach(self.base)
            net=Modality(self.base,rep)
            data=tapes(self.tasks,rep,'cpu')
            loss=net.loss((self.x,self.m),data,torch.zeros(2,16,dtype=torch.long))
            self.assertTrue(0<loss.item()<100)
            loss.backward()
            for p in (net.q.weight,net.k.weight,net.operation.weight,net.op.weight,
                      self.base.model.layers[-2].mlp.down_proj.right,
                      self.base.model.layers[-1].self_attn.q_proj.right):
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum()>0)
            self.assertIsNone(self.base.lm_head.weight.grad)
            self.assertIsNone(self.base.model.embed_tokens.weight.grad)
            detach(self.base)

    def test_causal(self):
        attach(self.base)
        net=Modality(self.base,'R2')
        rows,valid,at,kind=tapes(self.tasks,'R2','cpu')
        before=net.forced((self.x,self.m),(rows,valid,at,kind))[0]
        rows[:,10:,0]=5
        after=net.forced((self.x,self.m),(rows,valid,at,kind))[0]
        torch.testing.assert_close(before[:,:11],after[:,:11])
        def reject(*_):
            raise AssertionError("language projection")
        hook=self.base.lm_head.register_forward_pre_hook(reject)
        try:
            for p in emit(net,(self.x,self.m)):
                self.assertLessEqual(len(p['actions']),96)
                self.assertEqual(p['tape'][0][0],22)
        finally:
            hook.remove()
