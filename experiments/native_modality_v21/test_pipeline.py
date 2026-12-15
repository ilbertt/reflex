"""Run on Boat with CPU torch and a C11 compiler. No pretrained weights."""
from pathlib import Path
import tempfile
import unittest

from reflex.graph import lower
from reflex.regions import build
from ..native_modality_v19.record import engines
from .feedback import observation,splice
from .corpus import identify,CASES
from .search import probe,confirmation,commit
from .generator_layout import relabel


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work=tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        vm,run,tape=engines(Path(work.name))
        cls.vm,cls.run_vm,cls.tape=staticmethod(vm),staticmethod(run),tape

    def test_counterexamples(self):
        correct=build([0,0,0,0,0,0,1,0])
        failed=build([0,0,0,0,1,0,1,0])
        self.assertEqual(identify(correct),identify(relabel(correct)))
        p=probe(self.vm,[failed,correct],[[[2147483647,1,-1],3,None,3]])
        self.assertEqual(p['selected'],1)
        square=[build([0,0,3,1,0,0,k,1]) for k in (0,2)]
        self.assertEqual(probe(self.vm,square,[[[1,1,1],1,9,9]])['selected'],1)
        length=build([0,0,0,1,0,0,0,0])
        double=build([0,0,1,1,0,2,0,0])
        self.assertEqual(probe(self.vm,[double,length],[[[-1],-1,1,-1]])['selected'],1)

    def test_scope(self):
        g=build([0]*8)
        app=dict(revision=5,actions=g,state=-7)
        answers=[[[1],1,1,1]]
        token=confirmation('a',5,g,answers)
        for name,rev in [('b',5),('a',4)]:
            with self.assertRaises(ValueError):
                commit(app,name,rev,g,answers,token)
        self.assertEqual(commit(app,'a',5,g,answers,token)['state'],-7)
        self.assertEqual(app['revision'],5)

    def test_trace_and_replace(self):
        a,b=build([0]*8),build([0,1,2,0,0,1,0,0])
        graph,script,blocks=splice(a,b)
        self.assertEqual(graph,b)
        self.assertGreaterEqual(blocks,2)
        public=[[xs,s,*self.vm(lower(b),xs,s)[1:3]] for xs,s in CASES[:6]]
        for candidate in (dict(actions=a),dict(actions=b),dict(actions=b[:2],stopped=False)):
            r=observation(self.run_vm,self.tape,public,candidate)
            self.assertEqual(len(r['vector']),64)
            self.assertEqual(r['counters']['passed']==6,candidate['actions']==b)

    def test_pointer_gradient(self):
        import torch
        from .controller import Controller,tensors,allowed
        torch.set_num_threads(1)
        data=[dict(id=str(i),actions=g,labels=[0]*len(g))
              for i,g in enumerate([build([0]*8),build([1,1,1,1,0,0,0,0])])]
        inputs=torch.zeros(2,7,32),torch.ones(2,7,dtype=torch.bool)
        state=tensors(data,'cpu')
        net=Controller(32,list(range(32)))
        for mode in ('plain','effect','align','repair'):
            net.zero_grad()
            loss=net.objective(inputs,state,mode,teacher=torch.ones(2,64),
                               obs=torch.ones(2,64) if mode=='repair' else None)
            self.assertTrue(0<loss.item()<100)
            loss.backward()
            self.assertTrue(torch.isfinite(net.queries.weight.grad).all())
        for op,valid in [(29,[22]),(22,[23]),(25,[14,15,25]),(13,[0,22,23])]:
            mask=allowed(torch.tensor([[[op,0,0,0,0,0]]]))
            self.assertEqual(mask[0].nonzero().flatten().tolist(),valid)
