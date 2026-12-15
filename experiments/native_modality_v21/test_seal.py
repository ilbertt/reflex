"""Offline tests on Boat only. These import the sealed evaluation steward."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from .seal import (EXTRA, HI, LO, LIVE, body, digest, engines, interpret,
                   lower, panels, relabel, seal, topology, verify)


class Witnesses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.host, cls.live, cls.all_rows = panels()
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        vm, traced, _ = engines(Path(tmp.name))
        cls.vm, cls.traced = staticmethod(vm), staticmethod(traced)

    def test_panel_boundaries(self):
        self.assertEqual(len(self.all_rows), 74)
        self.assertEqual([sum(t["cohort"]==c for t in self.host) for c in "ABCD"], [16]*4)
        self.assertEqual(["setup" in t for t in self.live], [False]*6+[True]*2)
        all_prompts = {t[k] for k in ("request","paraphrase") for t in self.all_rows}
        self.assertEqual(len(all_prompts), 148)
        for t in self.all_rows:
            host = t["cohort"] in "ABCD"
            self.assertEqual([len(t[k]) for k in ("public","probes","hidden")],
                             [6,12,96] if host else [3,6,96])
            cases = t["public"]+t["probes"]+t["hidden"]
            self.assertEqual(len({digest(c[:2]) for c in cases}), len(cases))
            self.assertTrue(any(not c[0] for c in cases))
            self.assertTrue(any(len(c[0])==64 for c in cases))
            self.assertTrue(all(c[2] is not None for c in t["public"]))
            if not host:
                self.assertEqual([(x,s) for x,s,_,_ in t["public"]], LIVE)
                self.assertEqual([(x,s) for x,s,_,_ in t["probes"]], EXTRA)

    def test_layout_and_control(self):
        collection = {}
        for t in self.host:
            a=t["actions"]
            b=relabel(a, int(t["id"],16))
            self.assertEqual(topology(a),topology(b))
            collection.setdefault(t["cohort"],set()).add(topology(a))
        self.assertEqual(len(collection["C"]),4)
        self.assertTrue(collection["C"].isdisjoint(collection["A"] | collection["B"]))

    def test_boundary_semantics(self):
        def case(t,xs,s,expected):
            c=interpret(body(t["source"]),xs,s)
            self.assertEqual(c,(*expected,xs))
            self.assertEqual(self.vm(lower(t["actions"]),xs,s)[:4],c)
        # Successor of HI traps before squaring and cannot replace the prior state.
        item=next(t for t in self.host if "(s+1)*(s+1)" in t["source"])
        case(item,[],HI,(6,0,HI))
        case(item,[],1,(0,4,4))
        # Even a representable final sum can contain a trapping intermediate.
        addition=self.live[-1]["setup"]
        case(addition,[HI,1,-1],2,(6,0,2))
        case(addition,[LO,-1,1],3,(6,0,3))
        case(addition,[HI,-1,1],4,(0,HI,4))
        # The initial stop must precede a suffix which would overflow.
        prefix=self.live[4]
        case(prefix,[0,HI,1],2,(0,0,2))

    def test_failed_witness(self):
        row=dict(self.host[0])
        row["public"]=[[[1],3,None,3], [[1],3,0,3]]
        with self.assertRaises(ValueError):
            verify(row,self.vm,self.traced)

    def test_manifest_and_public_projection(self):
        with tempfile.TemporaryDirectory() as name:
            d=Path(name)
            seal(d)
            manifest=json.loads((d/"manifest.json").read_bytes())
            self.assertEqual(manifest["cases"],64*114+10*105)
            self.assertGreater(manifest["overflows"],0)
            self.assertLessEqual(manifest["max_fuel"],50000)
            for filename,sha in manifest["sha256"].items():
                self.assertEqual(hashlib.sha256((d/filename).read_bytes()).hexdigest(),sha)
            pub=json.loads((d/"public.json").read_bytes())
            self.assertEqual(len(pub),64)
            for r in pub:
                self.assertEqual(set(r),{"id","request","paraphrase","public","probes"})
            with self.assertRaises(FileExistsError):
                seal(d)
