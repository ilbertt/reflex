"""Numerical DPO regression using a tiny local model. Fixtures never enter a training manifest."""
import json
from pathlib import Path
import tempfile
import unittest

from test_modeling import tiny_checkpoint, Engine, Settings, torch
from feedback import probe
from preference import trajectory, logps, dpo_loss


class PreferenceTest(unittest.TestCase):
    def test_one_real_update_raises_relative_loglikelihood_for_verified_behavior(self):
        torch.set_num_threads(1)
        root=Path(__file__).resolve().parents[1]
        with (root/"dataset/verified.jsonl").open() as f:
            row=next(r for line in f if (r:=json.loads(line))["split"]=="train"
                     and r["family"]=="word_calculator")
        # A controlled no-op fixture terminates normally but fails this calculator's
        # task oracle. No negative or positive here is represented as a model sample.
        correct=row["native"]
        wrong=[64,513,6,80,80,37,65]  # xor eax,eax; yield
        self.assertTrue(probe(row,correct,1337)[0])
        outcome,code,observation=probe(row,wrong,1337)
        self.assertIsNotNone(code)
        self.assertFalse(outcome)
        self.assertGreater(observation["frames"],0)
        with tempfile.TemporaryDirectory() as work:
            folder=Path(work)
            tiny_checkpoint(folder,"qwen")
            engine=Engine(folder,Settings("native"),device="cpu").eval()
            examples=[trajectory(engine,row["prompt"],words) for words in (correct,wrong)]
            policy=logps(engine,examples)
            ref_margin=(policy[0]-policy[1]).detach().clone()
            loss,delta=dpo_loss(policy[:1],policy[1:],ref_margin[None],.1)
            self.assertAlmostEqual(float(loss.detach()),0.69314718,places=5)
            self.assertEqual(float(delta.detach()),0.)
            optimizer=torch.optim.AdamW(engine.trainable().values(),lr=.001,weight_decay=0)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                final=logps(engine,examples)
                new_loss,relative=dpo_loss(final[:1],final[1:],ref_margin[None],.1)
            self.assertGreater(relative.item(),0.)
            self.assertLess(new_loss.item(),loss.detach().item())


if __name__=="__main__":
    unittest.main()
