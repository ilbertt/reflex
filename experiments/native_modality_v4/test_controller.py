import hashlib
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import corpus
from .controller_codec import EMPTY, Observation, StorageAssembly, decode_packet, encode_packet, word
from .controller_data import trace
from .controller_demo import live
from .controller_model import Controller
from .controller_replay import execute
from .controller_run import generate
from .storage import Storage


class ControllerTest(unittest.TestCase):
    def test_equivalent_lexical_and_numeric_encodings(self):
        asm = StorageAssembly()
        for case in corpus.cases("test"):
            for packet in corpus.teacher(case, memory=True):
                self.assertEqual(decode_packet(encode_packet(packet)), packet)
                self.assertEqual(asm.parse(asm.line(packet)[:-1]), packet)

    def test_native_inference_enforces_no_text_boundary(self):
        policy = Controller(12).eval()
        with torch.no_grad():
            for p in policy.parameters():
                p.zero_()
            policy.verb.bias[word(1)] = 1.
            policy.parameter.bias[EMPTY] = 1.
            policy.operand.bias[EMPTY] = 1.
        with patch.object(StorageAssembly, "parse", side_effect=AssertionError), \
             patch.object(StorageAssembly, "line", side_effect=AssertionError), \
             patch("experiments.native_modality_v4.controller_run.MAX_PACKETS", 3):
            emitted = generate(policy, "Inspect my files.", Storage([]))
        self.assertEqual(emitted["packets"], [[1]]*3)
        self.assertEqual(emitted["parser_calls"], 0)
        self.assertNotIn("lexical_tokens", emitted)
        execute(Storage([]), emitted)

    def test_discovery_and_numeric_status_mask_independent(self):
        examples = corpus.cases("train")
        # Find two layouts with different handles for the same object.
        c, other = examples[0], next(case for case in examples[1:] if
            corpus.library_handles(case)[1] != corpus.library_handles(examples[0])[1])
        states = []
        for case in (c, other):
            store = corpus.build(case, memory=True)
            obs = Observation()
            self.assertFalse(obs.objects.any())
            obs.update((2,), store.step((2,)), feedback=False)
            states.append(obs.objects[corpus.library_handles(case)[1]-1])
            self.assertFalse(obs.feedback.any())
            obs.update((6,16,2), (4,), feedback=True)
            self.assertEqual(obs.feedback[4], 1.)
        np.testing.assert_array_equal(*states)

    def test_fault_targets_correction_after_actual_refusal(self):
        case = corpus.cases("train")[0]
        actions = corpus.teacher(case)
        row = trace(case.prompt, corpus.build(case), actions, feedback=True, corrupt=True)
        where = next(i for i, (actual, gold) in enumerate(zip(row.packets, row.targets)) if actual != gold)
        self.assertEqual(row.packets[where+1], row.targets[where])
        self.assertEqual(row.receipts[where+1][4], 1.)

    def test_disk_backed_same_store_restarts_and_invalid_candidate(self):
        def oracle(case, store):
            packets = corpus.teacher(case, version=int(bool(case.previous)))
            receipts = [list(store.step(p)) for p in packets]
            return dict(packets=list(map(list, packets)), receipts=receipts,
                        final_image_sha256=hashlib.sha256(store.dump()).hexdigest())
        demo = live(False, {}, oracle)
        self.assertTrue(demo["first"]["execution"]["success"])
        self.assertTrue(demo["second"]["execution"]["success"])
        self.assertTrue(demo["preserved"])
        self.assertTrue(demo["invalid_candidate"]["rejected"])
        self.assertEqual(demo["independent_event_processes"], 2)
        self.assertEqual(demo["event_worker_neural_modules"], [])
        self.assertTrue(all(x["state"]["success"] for x in demo["first_arrivals"]+demo["second_arrivals"]))


if __name__ == "__main__":
    unittest.main()
