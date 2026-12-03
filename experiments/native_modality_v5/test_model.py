import unittest
from unittest.mock import patch
import numpy as np
import torch

from . import suite
from .device import World
from .event_abi import A, Op, STALE
from .model_codec import (Assembly, Observed, KEY, NODE, SLOTS, NODES, WIDTH, PAD, EMPTY,
                          align_oracle, encode, decode, word)
from .model_data import collect, Tables
from .model_net import Policy
from .model_run import guard, generate
from collections import Counter


class ControllerTests(unittest.TestCase):
    def test_numeric_only_and_condition_intervention(self):
        m=Policy(12).eval()
        with torch.no_grad():
            for p in m.parameters():p.zero_()
            m.tag.bias[word(A.STATUS)]=10;m.op.bias[EMPTY]=10
            m.args.bias.view(WIDTH-2,-1)[:,EMPTY]=10
        with guard("typed"),patch.object(suite,"teacher",side_effect=AssertionError),patch.object(
                suite,"reference_library",side_effect=AssertionError):
            r=generate(m,"Observe current resources.",World({}),"typed",max_passes=3)
        self.assertEqual(r["packets"],[[int(A.STATUS)]]*3)
        self.assertEqual(r["parsed_lines"],0)
        self.assertEqual(r["at_pass"],[1,2,3])
        self.assertNotIn("tokens",r)
        p=(3,int(Op.CALL),1,0);r=(3,int(Op.CALL),2,3)
        self.assertEqual(align_oracle(p,[r],Counter(),"oracle_slot"),(3,int(Op.CALL),2,0))
        self.assertEqual(align_oracle(p,[r],Counter(),"oracle_edge"),(3,int(Op.CALL),1,3))
        self.assertEqual(align_oracle(p,[],Counter(),"oracle_both"),p)

    def test_object_pointer_and_edge_equivariance(self):
        m=Policy(16).eval()
        h=torch.randn(1,1,16);bank=torch.zeros(1,1,SLOTS,KEY)
        bank[:,:,0:2]=torch.randn(1,1,2,KEY)
        nodes=torch.zeros(1,1,NODES,NODE)
        nodes[:,:,0:3]=torch.randn(1,1,3,NODE)
        gold=torch.tensor(encode((A.ADD,Op.CALL,1,0)))[None,None]
        first=m.output(h,bank,nodes,"typed",gold)[0,0]
        swap=bank.clone();swap[:,:,[0,1]]=bank[:,:,[1,0]]
        e=nodes.clone();e[:,:,[0,2]]=nodes[:,:,[2,0]]
        second=m.output(h,swap,e,"typed",gold)[0,0]
        torch.testing.assert_close(first[2,[word(1),word(2)]],second[2,[word(2),word(1)]])
        torch.testing.assert_close(first[3,[word(0),word(2)]],second[3,[word(2),word(0)]])
        self.assertLess(float(first[3,word(5)].detach()),-9999.)

    def test_stale_repair_teaches_real_rollback(self):
        case=suite.cases("train")[0]
        world=suite.setup(case,suite.reference_library())
        rows=suite.teacher(case,"memory",world=world)
        trace=collect(case.prompt,world,rows,"typed",True,Tables(),Tables())
        self.assertTrue(suite.verify(case,world)["success"])
        abort=next(i for i,(_,a,_) in enumerate(trace.steps) if a==(A.TX_ABORT,))
        self.assertEqual(trace.steps[abort][2][0][STALE],1.)
        self.assertNotEqual(trace.steps[abort-1][0],trace.steps[abort-1][1])
        self.assertEqual(trace.steps[abort+1][1],(A.TX_BEGIN,))
        for p in rows:self.assertEqual(decode(encode(p)),p)
        self.assertEqual(Assembly.parse(Assembly.line(rows[-1])[:-1]),rows[-1])

    def test_discovered_metadata_reaches_only_typed_key(self):
        w=World({});suite.apply(w,suite.helpers()[0][2]);rc=w.step((A.DISCOVER,))
        typed=Observed("typed");flat=Observed("flat")
        typed.update((A.DISCOVER,),rc);flat.update((A.DISCOVER,),rc)
        self.assertFalse(np.array_equal(typed.bank,flat.bank))
        self.assertEqual(np.count_nonzero(typed.bank.any(1)),1)
        self.assertEqual(np.count_nonzero(flat.bank.any(1)),1)
