"""Offline steward checks. The authoring data must never enter a model worker."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from .seal import (EXTRA, LIVE, PUBLIC, body, digest, engines, lower, panels, relabel,
                   run, seal, topology, witness)


class Steward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.final,cls.live,cls.dev=panels()
        cls.by_id={t['id']:t for t in cls.final}
        work=tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        vm,trace,_=engines(Path(work.name))
        cls.vm,cls.trace=staticmethod(vm),staticmethod(trace)

    def test_shared_cases(self):
        self.assertEqual((len(self.final),len(self.live),len(self.dev)),(64,8,16))
        for r in self.final+self.dev+self.live:
            live=r['cohort']=='guest'
            self.assertEqual(len(set(r['words'])),4)
            self.assertEqual(len(r['hidden']),96)
            self.assertEqual([(x,s) for x,s,y,t in r['public']],LIVE if live else PUBLIC)
            if live:
                self.assertEqual([(x,s) for x,s,y,t in r['probes']],EXTRA)
                self.assertEqual(r['request'],r['words'][2])
            checks=r['public']+r['hidden']+r.get('probes',[])
            self.assertEqual(len({digest(c[:2]) for c in checks}),len(checks))
            self.assertTrue(any(len(c[0])==64 for c in checks))
            self.assertTrue(any(not c[0] for c in checks))
            self.assertTrue(all(c[2] is not None or c[1]==c[3] for c in checks))

    def test_complement(self):
        for t in self.final:
            u=self.by_id[t['counterpart']]
            self.assertEqual(u['counterpart'],t['id'])
            self.assertEqual(t['cohort'],u['cohort'])
            self.assertEqual(topology(t['actions']),topology(u['actions']))
            inputs=[c[:2] for c in t['hidden']+t['public']]
            self.assertTrue(any(run(body(t['source']),x,s)!=run(body(u['source']),x,s)
                                for x,s in inputs))

    def test_shapes(self):
        groups={}
        for r in self.final:
            flow=topology(r['actions'])
            groups.setdefault(r['cohort'],set()).add(flow)
            self.assertEqual(flow,topology(relabel(r['actions'])))
        self.assertEqual(len(groups['A']|groups['B']),8)
        self.assertEqual(len(groups['C']),4)
        self.assertTrue(groups['C'].isdisjoint(groups['A']|groups['B']))

    def test_boundary_decisions(self):
        def check(i,x,s,y,t):
            r=self.by_id[i]
            target=(6 if y is None else 0,y or 0,t,x)
            self.assertEqual(run(body(r['source']),x,s),target)
            self.assertEqual(self.vm(lower(r['actions']),x,s)[:4],target)
        maxint=2**31-1
        check('7cb70c',[maxint,1],7,None,7)
        check('900c50',[0,maxint],7,7,7)
        check('11fda9',[maxint,8,-8],4,None,4)
        check('21a430',[],4,6,6)
        check('4fb38c',[2,1],3,6,6)
        check('2a0cb4',[0,2,1,2],2,1,2)
        check('2a0cb4',[0,2,1,2],8,0,8)
        check('288d13',[],-1,0,-1)
        check('a72335',[],0,1,1)
        check('bc4139',[5,5,5,5],5,2,5)
        check('0272bf',[5,5,5,5],5,3,5)
        check('7830de',[1,2,3,1],6,2,2)
        check('ed68a3',[4,1,4,4],4,2,2)

    def test_failed_witness(self):
        t=self.by_id['21a430']
        incorrect=dict(t,actions=self.by_id['b221c0']['actions'])
        with self.assertRaises(ValueError):
            witness(incorrect,self.vm,self.trace)

    def test_commitment(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            seal(d)
            data=json.loads((d/'manifest.json').read_bytes())
            self.assertEqual(data['total'],88)
            self.assertEqual(data['cases'],80*102+8*105)
            self.assertGreater(data['overflows'],0)
            for name,expected in data['sha256'].items():
                self.assertEqual(hashlib.sha256((d/name).read_bytes()).hexdigest(),expected)
            public=json.loads((d/'public.json').read_bytes())
            self.assertTrue(all(set(t)=={'id','words','public'} for t in public))
            with self.assertRaises(FileExistsError):
                seal(d)
