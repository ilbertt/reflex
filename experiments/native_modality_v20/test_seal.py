"""Only the offline verifier runs these tests, never a training process."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from experiments.native_modality_v17.corpus.build import engines
from reflex.graph import lower
from reflex.regions import build
from .oracle import oracle
from .seal import HI, LO, alternate, panels, seal, trajectory, check_holdouts, digest, local_audit


class Contracts(unittest.TestCase):
    def test_layout(self):
        rows, guests, calibration, all_tasks = panels()
        self.assertEqual(Counter(r["cohort"] for r in rows), dict(A=8,B=12,C=12,D=8,E=8))
        self.assertEqual((len(guests),len(calibration),len(all_tasks)), (6,8,64))
        self.assertEqual(["setup" in r for r in guests], [False]*4+[True]*2)
        for task in all_tasks:
            guest = task["cohort"] in ("guest","setup")
            self.assertEqual(len(task["public"]), 3 if guest else 6)
            if guest:
                self.assertRegex(task["request"], r"^[A-Za-z .,\-]{1,150}$")
            self.assertEqual(len(task["hidden"]), 96)
            self.assertTrue(all(y is not None for x,s,y,t in task["public"]))
            self.assertTrue(all(t == s for x,s,y,t in task["hidden"] if y is None))
            self.assertEqual(len({(tuple(x), s) for x,s,y,t in task["hidden"][:39]}),39)

    def test_topologies(self):
        rows, _, _, all_tasks = panels()
        info = check_holdouts(rows, sorted(digest(r["v"]) for r in all_tasks))
        self.assertEqual(info["reserved_tasks"],40)

    def test_oracle(self):
        # A final-only check would accept this input and return MAX.
        self.assertEqual(oracle([0]*8,[HI,1,-1],7), (None,7))
        self.assertEqual(oracle([0,1,0,3,0,0,0,1],[0,HI],7), (0,0))
        self.assertEqual(oracle([0,0,0,0,0,0,1,1],[LO],7), (None,7))
        self.assertEqual(oracle([0,0,0,0,0,1,0,0],[1,2],7), (7,7))
        self.assertEqual(oracle([0,0,0,0,0,2,2,1],[-1,2],7), (9,9))
        # A gated-out term must not trigger overflow.
        self.assertEqual(oracle([0,0,1,4,0,0,0,1],[LO],HI), (0,0))

    def test_replay(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            seal(folder)
            manifest = json.loads((folder/"manifest.json").read_bytes())
            self.assertEqual(manifest["total"],64)
            self.assertGreater(manifest["overflows"],0)
            for name, digest in manifest["sha256"].items():
                self.assertEqual(hashlib.sha256((folder/name).read_bytes()).hexdigest(), digest)
            public = json.loads((folder/"public.json").read_bytes())
            self.assertEqual(len(public),48)
            self.assertTrue(all(set(t)=={"id","request","public"} for t in public))
            with self.assertRaises(FileExistsError):
                seal(folder)

    def test_trajectory(self):
        origin = [1]*8
        target = [2,3,2,3,0,0,2,1]
        path = trajectory(target,origin)
        self.assertEqual(origin,[1]*8)
        self.assertEqual(path["start"],origin)
        self.assertEqual(path["states"][-1]["graph"], build(target))
        self.assertEqual(len(path["states"]),path["action_count"]+1)
        self.assertEqual(trajectory(origin,origin)["commands"],[])
        self.assertNotEqual(lower(build(target)),lower(alternate(build(target))))


class ExactABI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.run_vm = staticmethod(engines(Path(temp.name))[0])

    def test_intermediate_overflow_replacement(self):
        # Two extensions of identity agree on ordinary inputs. One adds before
        # subtracting, so its failure must discard a staged state update.
        prefix = [[3,1,0,0],[5,2,1,0],[4,2,0,0]]
        changed = prefix+[[6,1,1,2],[7,1,1,2],[13,1,0,0]]
        identity = prefix+[[13,1,0,0]]
        for x in [LO,-1,0,1,HI-1]:
            self.assertEqual(self.run_vm(identity,[],x)[:4], self.run_vm(changed,[],x)[:4])
        self.assertEqual(self.run_vm(identity,[],HI)[:4], (0,HI,1,[]))
        self.assertEqual(self.run_vm(changed,[],HI)[:4], (6,0,HI,[]))
        self.assertEqual(self.run_vm([[5,1,LO,0],[5,2,-1,0],[20,3,1,2],[13,3,0,0]],[],0)[0],6)

    def test_unsigned_bytes_bounds_and_recursion(self):
        # Byte references are unsigned. The ABI rejects rather than wraps a bad store.
        for value in [-1,0,255,256]:
            rows = [[5,1,1,0],[16,2,1,2],[5,3,value,0],[19,2,4,3],[18,5,2,4],[13,5,0,0]]
            want = (0,value) if value in (0,255) else (4,0)
            self.assertEqual(self.run_vm(rows,[],3)[:2],want)
        self.assertEqual(self.run_vm([[12,1,0,0],[13,1,0,0]],[],0)[0], 7)
        self.assertEqual(self.run_vm([[14,0,0,0]],[],0)[0], 5)

    def test_local_rescue(self):
        task = panels()[0][0]
        bad = list(task["v"])
        bad[7] = 1 - bad[7]
        stats = local_audit(bad,task,self.run_vm)
        self.assertFalse(stats["strict"])
        self.assertIn(["field",7,task["v"][7]],stats["local_wins"])

    def test_alias_and_transaction(self):
        prefix = [[11,1,0,0],[5,2,-9,0],[4,2,0,0],[19,1,3,2],[18,4,0,3]]
        self.assertEqual(self.run_vm(prefix+[[13,4,0,0]],[1],2)[:4], (0,-9,-9,[-9]))
        self.assertEqual(self.run_vm(prefix+[[18,4,0,2],[13,4,0,0]],[1],2)[:4], (4,0,2,[1]))
