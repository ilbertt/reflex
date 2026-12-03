import importlib.util
import unittest
from . import native_cpu,suite

class NativeScoreTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("wasmtime"),"requires pinned Wasmtime")
    def test_sandboxed_native_score(self):
        c=suite.cases("live")[0];w=suite.setup(c)
        for packet in suite.teacher(c):self.assertEqual(w.step(packet)[0],0)
        proof=native_cpu.run(w.dump())
        self.assertEqual(proof["comparisons"],512)
        self.assertGreater(proof["unique_outputs"],1)
        self.assertFalse(proof["privileged_executor"])
        self.assertTrue(any("x" in r["protection"] for r in proof["mappings"]))
