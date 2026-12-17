import contextlib
import math
import sys
import threading
import types
import unittest
from unittest import mock

from experiments.native_modality_v26.benchmark import bench
from experiments.native_modality_v26.gs1_provider import GS1Provider, MODELS


class DecisionRequest:
    @classmethod
    def model_validate(cls, value):
        return value


class Compiler:
    def compile(self, request):
        self.request = request
        order = {qid: tuple(q["criteria"]) for qid, q in request["questions"].items()}
        return types.SimpleNamespace(
            state=(1, 2, 3, 4), candidate_order=order,
            input_tokens=4 + 3 * len(order),
        )


class Value:
    def __init__(self, scores):
        self.log_p_final = types.SimpleNamespace(tolist=lambda: scores)


class Engine:
    mode = "reference"
    runtime_profile = None

    def __init__(self):
        self.compiler = Compiler()
        self.identity = {"resolved_model": "GS1-test"}
        self.last_stats = {}
        self.reply = None
        self.on_predict = None
        self.calls = []
        self.closed = 0

    def predict(self, compiled, **kwargs):
        self.calls.append(kwargs)
        if self.on_predict:
            self.on_predict(kwargs["cancelled"])
        if self.reply is not None:
            return self.reply
        result = {}
        for qid, question in self.compiler.request["questions"].items():
            choices = list(question["criteria"].values())
            winner = choices.index("B") if "B" in choices else 0
            norm = math.log(1+(len(choices)-1)*math.exp(-2))
            result[qid] = Value([-norm if i == winner else -2.0-norm for i in range(len(choices))])
        return result

    def close(self):
        self.closed += 1


class GS1ProviderTest(unittest.TestCase):
    def setUp(self):
        torch = types.ModuleType("torch")
        torch.inference_mode = contextlib.nullcontext
        schema = types.ModuleType("gs1.model.schema")
        schema.DecisionRequest = DecisionRequest
        modules = {"torch": torch, "gs1": types.ModuleType("gs1"),
                   "gs1.model": types.ModuleType("gs1.model"), "gs1.model.schema": schema}
        self.patch = mock.patch.dict(sys.modules, modules)
        self.patch.start()
        self.engine = Engine()
        self.provider = GS1Provider(self.engine)
        self.event = threading.Event()
        self.messages = [{"role": "user", "content": "Pick a type."}]

    def tearDown(self):
        self.patch.stop()

    def test_batch_counts_shared_tokens_once_and_grades_each_reply(self):
        batches = bench(self.provider)
        serial, joint = next(batches), next(batches)
        self.assertEqual(len(serial["samples"]), 10)
        self.assertEqual(len(joint["samples"]), 10)
        for sample in joint["samples"]:
            self.assertEqual(sample["input_tokens"], 4+3*4)
            self.assertEqual(len(sample["answers"]), 4)
            for answer in sample["answers"]:
                probability = answer["confidence"]
                self.assertAlmostEqual(answer["squared_error"], (probability-int(answer["correct"]))**2)

    def test_reversible_order_and_finite_log_scores(self):
        first = self.provider.choose(self.messages, ["A", "B"], self.event)
        second = self.provider.choose(self.messages, ["B", "A"], self.event)
        self.assertEqual((first["index"], second["index"]), (1, 0))
        for result in (first, second):
            self.assertEqual(result["ids"], [0, 1])
            self.assertAlmostEqual(result["scores"][1]-result["scores"][0],
                                   2.0 if result is first else -2.0)
            self.assertAlmostEqual(sum(map(math.exp, result["scores"])), 1.0)
            self.assertEqual((result["prefill"], result["reused"]), (7, 0))

    def test_malformed_native_replies(self):
        replies = [{}, {"choice": Value([0.0])}, {"choice": Value([0.0, 0.0])},
                   {"choice": Value([0.0, float("nan")])},
                   {"choice": Value([0.0, float("inf")])}, {"choice": Value("bad")}]
        for reply in replies:
            with self.subTest(reply=reply):
                self.engine.reply = reply
                with self.assertRaises(ValueError):
                    self.provider.choose(self.messages, ["A", "B"], self.event)

    def test_cancellation_before_during_and_after(self):
        self.event.set()
        with self.assertRaises(InterruptedError):
            self.provider.choose(self.messages, ["A"], self.event)
        self.assertEqual(self.engine.calls, [])

        self.event.clear()
        def cancel(cancelled):
            self.event.set()
            self.assertTrue(cancelled())
            raise TimeoutError()
        self.engine.on_predict = cancel
        with self.assertRaises(InterruptedError):
            self.provider.choose(self.messages, ["A"], self.event)

        self.event.clear()
        self.engine.on_predict = lambda cancelled: self.event.set()
        with self.assertRaises(InterruptedError):
            self.provider.choose(self.messages, ["A"], self.event)

    def test_batched_shared_context_and_close(self):
        self.engine.mode = "shared"
        with self.assertRaises(RuntimeError):
            self.provider.choose(self.messages, ["A", "B"], self.event)
        self.engine.runtime_profile = "qualified fixture"
        self.engine.last_stats["cache_hit"] = True
        questions = [{"id": "one", "instructions": "Choose.", "choices": ["A", "B"]},
                     {"id": "two", "instructions": "Choose again.", "choices": ["B", "A"]}]
        results = self.provider.choose_questions(self.messages, questions, self.event)
        self.assertEqual(list(results), ["one", "two"])
        self.assertEqual((results["one"]["index"], results["two"]["index"]), (1, 0))
        self.assertEqual(self.engine.calls[0]["mode"], "shared")
        self.assertEqual((results["one"]["prefill"], results["one"]["reused"]), (10, 4))
        self.provider.close()
        self.provider.close()
        self.assertEqual(self.engine.closed, 1)
        with self.assertRaises(RuntimeError):
            self.provider.choose(self.messages, ["A"], threading.Event())

    def test_load_uses_pinned_native_snapshot(self):
        engine_module = types.ModuleType("gs1.inference.engine")
        engine_module.Engine = mock.Mock()
        engine_module.Engine.from_pretrained.return_value = self.engine
        with mock.patch.dict(sys.modules, {"gs1.inference": types.ModuleType("gs1.inference"),
                                          "gs1.inference.engine": engine_module}):
            loaded = GS1Provider.load(local_files_only=True)
        self.assertIsInstance(loaded, GS1Provider)
        engine_module.Engine.from_pretrained.assert_called_once_with(
            MODELS["0.8B"][0], revision=MODELS["0.8B"][1], local_files_only=True)
        self.assertTrue(all(len(revision) == 40 and license == "apache-2.0"
                            for _, revision, license in MODELS.values()))


if __name__ == "__main__":
    unittest.main()
