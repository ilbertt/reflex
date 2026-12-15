"""Boat-only bridge tests for the exact resident numerical predictor."""
import ctypes as C
from pathlib import Path
import subprocess
import tempfile
import unittest

import torch

from reflex.graph import lower
from reflex.regions import build
from ...native_modality_v17.corpus.build import engines
from ...native_modality_v19.guest.test_lower import Graph,compile_subset
from ...native_modality_v21.generator_layout import relabel
from .build import ROOT,encoder,v17
from .fit import Student,canonical,features,BINS,WIDTH,OFFSET,export


class Direct(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        work=Path(tmp.name)
        cls.vm=staticmethod(engines(work)[0])
        cls.lower=staticmethod(compile_subset(work))
        (work/'encode22.inc').write_text(encoder())
        old=(v17.ROOT/'guest/decoder.h').read_text()
        c=(ROOT/'program22.inc').read_text()
        (work/'test.c').write_text("""
#include <string.h>
enum { W17=96, B17=4096, N19=96 };
struct graph19 { int version,generation,n,rows[96][6],confirm[8]; };
"""+old[old.index('static unsigned hash17'):old.index('static int encode17')]+
            old[old.index('static float dot17'):old.index('static int best17')]+
            c[:c.index('static int command22')]+"""
int propose(const struct model22 *m,int len,const char *s,struct graph19 *g){
    if(len!=sizeof(*m))return -1;
    return propose22(m,s,g);
}
int project(const struct model22 *m,const char *s,float *x){
    return encode22(m,s,x);
}
""")
        out=work/'test.so'
        subprocess.run(['cc','-std=c11','-Wall','-Werror','-shared','-fPIC','-O2',
                        '-fsanitize=undefined','-fno-sanitize-recover=all',str(work/'test.c'),
                        '-o',str(out),'-lm'],check=True)
        lib=C.CDLL(str(out))
        cls.propose=lib.propose
        cls.propose.argtypes=[C.c_char_p,C.c_int,C.c_char_p,C.POINTER(Graph)]
        cls.project=lib.project
        cls.project.argtypes=[C.c_char_p,C.c_char_p,C.POINTER(C.c_float)]

    def test_renumber(self):
        for v in ([0]*8,[1,3,1,3,0,1,3,1],[2,0,1,3,0,0,2,1]):
            g=build(v)
            rows=canonical(relabel(g))
            self.assertEqual(rows,canonical(g))
            alternate=self.lower([r+[0,0] for r in rows])
            self.assertIsNotNone(alternate)
            for xs,s in (([],1),([3,2,0,-1],4),([2147483647,1],17)):
                self.assertEqual(self.vm(lower(g),xs,s)[:4],self.vm(alternate,xs,s)[:4])

    def test_export_and_features(self):
        torch.manual_seed(222)
        net=Student()
        net.words.data.normal_()
        scale=torch.rand(BINS)
        data=export(net,scale)
        out=(C.c_float*WIDTH)()
        text='Count each item whose quantity exceeds 123.'
        self.assertEqual(self.project(data,text.encode(),out),0)
        x=torch.from_numpy(features(text))*scale
        expected=x.div(x.norm())@net.words
        torch.testing.assert_close(torch.tensor(list(out)),expected,rtol=1e-4,atol=1e-5)
        self.assertEqual(self.propose(data,len(data)-4,b'a',C.byref(Graph())),-1)
        self.assertEqual(self.propose(data,len(data),b'',C.byref(Graph())),1)

    def test_autoregressive_and_typed(self):
        # A coefficient fixture exercising a single traversal through independent
        # learned op and field projections. Not used in a boot image.
        net=Student()
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net.prev[24,0]=2
            net.prev[2,1]=2
            net.prev[13,2]=2
            net.op.weight[2,0]=1
            net.op.weight[13,1]=1
            net.op.weight[0,2]=1
            # Prefer register zero for every input. RET must use scalar 1.
            net.args.bias[OFFSET]=100
        g=Graph()
        data=export(net,torch.ones(BINS))
        self.assertEqual(self.propose(data,len(data),b'a',C.byref(g)),0)
        output=[list(row) for row in g.rows[:g.n]]
        self.assertEqual([r[0] for r in output],[22,23,24,2,13])
        self.assertEqual(output[-1][1],1)
        self.assertEqual(self.vm(self.lower(output),[1,7],4)[:4],(0,2,4,[1,7]))

    def test_no_future_rows(self):
        net=Student()
        x=torch.rand(1,BINS)
        rows=torch.zeros((1,20,4),dtype=torch.long)
        first,_=net(x,rows)
        rows[:,8:,0]=23
        second,_=net(x,rows)
        self.assertTrue(torch.equal(first[:,:9],second[:,:9]))
        self.assertFalse(torch.equal(first[:,9:],second[:,9:]))
