"""Numerical relocation and parameter-learning fixtures. These fixtures never enter study evidence."""
import unittest
from dataclasses import replace
from .library import decode_library,world_for,features
from .model import wrapper
from .. import suite
from ..event_abi import T


class GeneratedObjectTests(unittest.TestCase):
    def test_subgraphs_do_not_import_handler_subscriptions(self):
        c=suite.cases("train")[0];w=suite.setup(c)
        suite.apply(w,suite.teacher(c,world=w))
        handlers=w.snapshot()["handlers"]
        objects,roots=decode_library(w.catalog(),[slot for slot,_ in handlers.values()])
        ev={k:roots[v[0]] for k,v in handlers.items()}
        for s in (c.seed,c.seed+1):
            case=replace(c,seed=s)
            fresh,loc=world_for(case,objects)
            self.assertFalse(fresh.snapshot()["handlers"])
            suite.apply(fresh,wrapper(ev,loc,{}))
            self.assertTrue(suite.verify(case,fresh)["success"])
            ids,bodies=features(fresh.catalog(),True)
            self.assertEqual(len(ids),len(bodies))
            self.assertTrue(all(any(v) for v in bodies))
