import unittest
from unittest.mock import patch
import torch

from experiments.native_modality_v5 import suite
from experiments.native_modality_v5.event_abi import A,Op,T,OK,DENIED,TYPE,CONFLICT,STALE
from . import data,exact
from .device import BindingDevice,BIND,DISCOVER_BINDINGS,ADD_LITERAL,unpack
from .study import setup,parts

class BindingTests(unittest.TestCase):
    def test_relocation_permissions_and_revisions(self):
        c=data.support()[0];w=setup(c)
        program=data.teacher(c,w);defs,regs=parts(program)
        d=BindingDevice(w,c.case.prompt,c.case.seed)
        self.assertEqual(d.step([int(A.TX_BEGIN)]),(OK,))
        for p in defs:self.assertEqual(d.step(list(map(int,p)))[0],OK)
        events,handlers,literals=unpack(d.discover())
        for _,kind,slot,version in regs:
            ev=next(r for r in events if r[1]==kind and r[4])
            h=next(r for r in handlers if r[1]==slot)
            self.assertEqual(d.step([BIND,ev[0],h[0],version])[0],OK)
        self.assertEqual(d.step([int(A.TX_COMMIT)])[0],OK)
        self.assertTrue(suite.verify(c.case,w)["success"])
        image=w.dump()
        d.step([int(A.TX_BEGIN)])
        self.assertEqual(d.step([BIND,next(r[0] for r in events if not r[4]),h[0],version])[0],DENIED)
        self.assertEqual(d.step([int(A.TX_COMMIT)])[0],CONFLICT)
        self.assertEqual(image,w.dump())
        d.step([int(A.TX_BEGIN)])
        self.assertEqual(d.step([BIND,ev[0],h[0],version+1])[0],STALE)
        d.step([int(A.TX_COMMIT)]);self.assertEqual(image,w.dump())
        self.assertNotEqual(events,unpack(BindingDevice(w,c.case.prompt,c.case.seed+1).discover())[0])
    def test_exact_value_transport(self):
        w=exact.fixture();s=exact.sample(277,exact.KNOWN[3]);scope=BindingDevice(w,s.prompt,s.seed,handle_base=s.base)
        self.assertEqual(scope.step([BIND,*s.gold,1])[0],0)
        sel=w.deliver((s.expected[0],100,0,0,50,5,0))
        self.assertEqual(tuple(sel[2:4]),tuple(s.expected[1:]))
        w=exact.fixture();d=BindingDevice(w,"Set the cutoff to 37 instead of 58.",327)
        d.step([int(A.BEGIN),int(T.EVENT),int(T.INT)])
        lit=next(r for r in unpack(d.discover())[2] if r[1]==37)
        self.assertEqual(d.step([ADD_LITERAL,lit[0]])[0],OK)
        self.assertEqual(d.step([int(A.SAVE),30,0])[0],OK)
        self.assertIn(37,w.catalog()[-1])
    def test_holdout_integrity(self):
        self.assertEqual(data.audit()["fresh"],48)
        corpus=exact.cases()
        self.assertFalse({x for r in corpus["train"] for x in r.refs}&{x for r in corpus["new_values"] for x in r.refs})

class GuardTests(unittest.TestCase):
    def test_guard_type_and_version_faults_are_atomic(self):
        from .guard_probe import mk
        w=mk();d=BindingDevice(w,"Observe.",42);e=d.event_ids[1]
        handler=d.handler_ids[20];pred=d.handler_ids[30]
        action=[BIND,e,handler,1,pred,1,90,0]
        self.assertEqual(d.step(action)[0],CONFLICT)
        before=w.dump()
        for bad,code in (([BIND,e,handler,1,handler,1,90,0],TYPE),([BIND,e,handler,1,pred,2,90,0],STALE)):
            d.step([int(A.TX_BEGIN)]);self.assertEqual(d.step(bad)[0],code)
            self.assertEqual(d.step([int(A.TX_COMMIT)])[0],CONFLICT);self.assertEqual(before,w.dump())
        d.step([int(A.TX_BEGIN)]);self.assertEqual(d.step(action)[0],0);self.assertEqual(d.step([int(A.TX_COMMIT)])[0],0)
        # Replacing the condition object does not retarget an already pinned dependency.
        suite.apply(w,[(A.BEGIN,T.EVENT,T.BOOL),(A.ADD,Op.TRUE),(A.SAVE,30,1)])
        self.assertEqual(w.deliver((2,1,10,0,50,4,0))[0],0)
        self.assertEqual(w.snapshot()["jobs"],[])
        w.deliver((2,2,10,0,0,4,0));self.assertEqual(len(w.snapshot()["jobs"]),1)
