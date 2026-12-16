"""Boat. Compare freestanding interpreter, exported neural decoder, VM and witnesses."""
import ctypes as C
from pathlib import Path
import subprocess
import tempfile
import unittest

import torch

from reflex.graph import lower
from ...native_modality_v17.corpus.build import engines
from ...native_modality_v19.guest.test_lower import Graph,compile_subset
from .build import ROOT,encoder,v17
from .corpus import tasks,execute,signature,bank,VISIBLE,EXTRA
from .fit import Student,features,BINS,WIDTH,LIMIT,export


class Direct(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        work=Path(tmp.name)
        cls.vm=staticmethod(engines(work)[0])
        cls.lower=staticmethod(compile_subset(work))
        (work/'encode23.inc').write_text(encoder())
        old=(v17.ROOT/'guest/decoder.h').read_text()
        c=(ROOT/'program23.inc').read_text()
        (work/'test.c').write_text("""
#include <string.h>
enum { W17=96, B17=4096, N19=96 };
struct graph19 { int version,generation,n,rows[96][6],confirm[8]; };
"""+old[old.index('static unsigned hash17'):old.index('static int encode17')]+
            old[old.index('static float dot17'):old.index('static int arg17')]+
            c[:c.index('static int command23')]+"""
int propose(const struct model23 *m,int len,const char *s,int *out,int *count){
    if(len!=sizeof(*m))return -1;
    return emit23(m,s,out,count);
}
int project(const struct model23 *m,const char *s,float *x){
    return encode23(m,s,x);
}
int expand(const int *t,int n,struct graph19 *g){
    return graph23(t,n,g);
}
""")
        out=work/'test.so'
        subprocess.run(['cc','-std=c11','-Wall','-Werror','-shared','-fPIC','-O2',
                        '-fsanitize=undefined','-fno-sanitize-recover=all',str(work/'test.c'),
                        '-o',str(out),'-lm'],check=True)
        lib=C.CDLL(str(out))
        ints=C.POINTER(C.c_int)
        cls.propose=lib.propose
        cls.propose.argtypes=[C.c_char_p,C.c_int,C.c_char_p,ints,ints]
        cls.project=lib.project
        cls.project.argtypes=[C.c_char_p,C.c_char_p,C.POINTER(C.c_float)]
        cls.expand=lib.expand
        cls.expand.argtypes=[ints,C.c_int,C.POINTER(Graph)]

    def graph(self,tape):
        g=Graph()
        if self.expand((C.c_int*len(tape))(*tape),len(tape),C.byref(g)):
            return None
        return [list(row) for row in g.rows[:g.n]]

    def test_bad_programs(self):
        for tape in ([],[1,28],[1,1,1,28],[1,10,1,28],[1,2,28,2],[1,2,99],
                     [48,1,28],[1,1,0,28],[1,1,2],[1]*13):
            self.assertIsNone(self.graph(tape))

    def test_export_and_features(self):
        torch.manual_seed(230)
        net=Student()
        net.words.data.normal_()
        scale=torch.rand(BINS)
        data=export(net,scale)
        out=(C.c_float*WIDTH)()
        text='Compute length minus 3 and keep state.'
        self.assertEqual(self.project(data,text.encode(),out),0)
        x=torch.from_numpy(features(text))*scale
        expected=x.div(x.norm())@net.words
        torch.testing.assert_close(torch.tensor(list(out)),expected,rtol=1e-4,atol=1e-5)
        tape=(C.c_int*LIMIT)()
        n=C.c_int()
        self.assertEqual(self.propose(data,len(data)-4,b'a',tape,C.byref(n)),-1)
        self.assertEqual(self.propose(data,len(data),b'',tape,C.byref(n)),1)
        rc=self.propose(data,len(data),text.encode(),tape,C.byref(n))
        gold=torch.zeros((1,LIMIT+1),dtype=torch.long)
        gold[0,:n.value]=torch.tensor(list(tape)[:n.value])
        preds=net(x.div(x.norm())[None],gold).argmax(-1)[0].tolist()
        self.assertEqual(list(tape)[:n.value],preds[:n.value])
        self.assertEqual(rc,0 if not preds[n.value] else 2)

    def test_no_future_rows(self):
        net=Student()
        x=torch.rand(1,BINS)
        tape=torch.zeros(1,LIMIT,dtype=torch.long)
        first=net(x,tape)
        tape[:,8:]=23
        second=net(x,tape)
        self.assertTrue(torch.equal(first[:,:9],second[:,:9]))
        self.assertFalse(torch.equal(first[:,9:],second[:,9:]))

    def test_training_and_panel(self):
        held=list(tasks())
        reserved={signature(t['tape']) for t in held[:-1]}
        examples=list(bank())
        self.assertIn(held[-1]['request'],[e['request'] for e in examples])
        forms={tuple(e['tape']) for e in examples}
        self.assertFalse(reserved.intersection(map(signature,forms)))
        for item in held:
            self.check(item['tape'],[(x,s) for x,s,*_ in item['hidden']])
        for form in forms:
            self.check(form,VISIBLE+EXTRA+[([],2147483647),([1],-2147483648)])

    def check(self,tape,cases):
        g=self.graph(tape)
        code=self.lower(g)
        host=lower(g)
        for xs,s in cases:
            y,st=execute(tape,xs,s)
            want=(6,0,s,xs) if y is None else (0,y,st,xs)
            self.assertEqual(self.vm(code,xs,s)[:4],want)
            self.assertEqual(self.vm(host,xs,s)[:4],want)
