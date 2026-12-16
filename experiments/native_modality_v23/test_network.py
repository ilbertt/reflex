"""CPU-only tiny random transformer fixture, no real model downloads."""
import unittest
from unittest.mock import patch
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
from ..native_modality_v17.train import run
from ..native_modality_v22.model import prefix,pad,detach
from .network import Stack,teacher,decode,FRACTIONS,active,ALLOWED


class Tokens:
    pad_token_id=0

    def encode(self,text,add_special_tokens=False):
        return [ord(c)%125+1 for c in text]


class Model(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        torch.set_num_threads(1)
        self.base=Qwen2ForCausalLM(Qwen2Config(vocab_size=128,hidden_size=64,intermediate_size=128,
            num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,
            max_position_embeddings=512)).eval().requires_grad_(False)
        self.rows=[[1,2,11,1,28],[2,1,28]]

    @patch.object(run,'DEVICE','cpu')
    def test_prefix(self):
        tok=Tokens()
        net=Stack(self.base,tok,'D',23)
        x=pad(prefix(self.base,tok,['short','longer']))
        loss,y,before=teacher(net,x,self.rows)
        loss[y>=0].mean().backward()
        for p in (net.x,net.y,self.base.model.layers[-1].mlp.down_proj.right):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum()>0)
        self.assertIsNone(self.base.lm_head.weight.grad)
        self.rows[0][2]=10
        after=teacher(net,x,self.rows)[-1]
        torch.testing.assert_close(before[:,:3],after[:,:3])
        with self.assertRaises(ValueError):
            decode(net,x,guide=self.rows)
        with patch.object(self.base.lm_head,'forward',side_effect=AssertionError):
            out=decode(net,x)
            self.assertTrue(all(len(p['tape'])<=96 for p in out))
        detach(self.base)

    @patch.object(run,'DEVICE','cpu')
    def test_migration(self):
        model=Stack(self.base,Tokens(),'C',23)
        last=set()
        for p in FRACTIONS:
            model.migrate(p)
            new=set(active(p))
            self.assertTrue(last<new)
            last=new
        self.assertEqual(last,set(ALLOWED)|{0,48})
        self.assertEqual(model.keep.sum(),len(ALLOWED)+1)
