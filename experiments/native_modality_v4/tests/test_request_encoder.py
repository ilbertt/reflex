"""Small CPU fixtures check the split boundary, projected features and real cache accounting."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from experiments.native_modality_v4 import request_encoder as e
from experiments.native_modality_v4.controller_codec import REQUEST_WIDTH


class FixtureTokenizer:
    def __call__(self, prompt, *, add_special_tokens, return_tensors):
        assert not add_special_tokens and return_tensors == "pt"
        return {"input_ids":torch.tensor([[ord(c) for c in prompt]])}


class FixtureNetwork(torch.nn.Module):
    def forward(self, *, input_ids, use_cache, return_dict):
        assert not use_cache and return_dict
        numeric = input_ids.float()
        hidden = torch.stack((numeric, numeric.square(), torch.ones_like(numeric)), dim=-1)
        return SimpleNamespace(last_hidden_state=hidden)


def fixture():
    enc = e.RequestEncoder.__new__(e.RequestEncoder)
    enc.device = torch.device("cpu")
    enc.tokenizer = FixtureTokenizer()
    enc.network = FixtureNetwork()
    enc.matrix = torch.from_numpy(e.projection(3))
    enc.network_calls = 0
    enc._counter = enc.network.register_forward_pre_hook(enc._count)
    enc.new_stage("train", ["aa", "ab"])
    enc.reset_statistics()
    return enc


class RequestFeatures(unittest.TestCase):
    def test_numeric_projection_and_exact_input_only(self):
        enc = fixture()
        self.assertTrue(np.array_equal(e.projection(3), e.projection(3)))
        first = enc.features("aa")
        self.assertEqual(first.shape, (REQUEST_WIDTH,))
        self.assertEqual(first.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(first)),1., places=5)
        self.assertFalse(np.array_equal(first, enc.features("ab")))
        with self.assertRaises(ValueError):
            enc.features("unseen request")
        self.assertEqual(enc.network_calls, 2)

    def test_caches_separate_training_panel_and_fresh_live_requests(self):
        enc = fixture()
        old = enc.features("aa")
        self.assertIs(old,enc.features("aa"))
        self.assertEqual(enc.statistics["cache_hits"],1)
        enc.new_stage("evaluation", None)
        current = enc.features("aa")
        self.assertIsNot(old,current)
        self.assertTrue(np.array_equal(old,current))
        with enc.fresh_requests():
            live = enc.features("aa")
            again = enc.features("aa")
            self.assertIsNot(live,again)
            self.assertEqual(enc.last["mode"],"live_fresh")
            self.assertEqual(enc.last["forward_calls"],1)
        self.assertIs(current,enc.features("aa"))
        self.assertEqual(enc.network_calls,4)
        self.assertEqual(enc.statistics["input_tokens_computed"],8)


if __name__ == "__main__":
    unittest.main()
