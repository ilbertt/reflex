"""Boat. Compile just the freestanding lowering for an independent ABI comparison."""
import ctypes as C
from pathlib import Path
import subprocess
import tempfile
import unittest

from ...native_modality_v16.study.oracle import Program
from ...native_modality_v17.corpus.build import engines
from .goals import cases, witnesses, test_witnesses as verify_panel
from reflex.graph import lower


class Graph(C.Structure):
    _fields_ = [('version',C.c_int),('generation',C.c_int),('n',C.c_int),
                ('rows',(C.c_int*6)*96),('confirm',C.c_int*8)]


def compile_subset(work):
    root=Path(__file__).resolve().parents[2]
    base=(root/'native_modality_v18/guest/program18.inc').read_text()
    edge=base[base.index('struct edge18'):base.index('static int lower18(')]
    edge=edge.replace('put18(', 'put19(').replace('edge18(', 'edge19(').replace('>=L17','>=R16_ROWS')
    source=Path(__file__).with_name('lower19.inc').read_text()
    source=source[source.index('enum { N19'):source.index('/* Check three visible')]
    src=work/'native.c'
    src.write_text("""
#include <string.h>
#include "vm.h"
struct graph19 {int version,generation,n,rows[96][6],confirm[8];};
""" + edge + source + """
int compile(const struct graph19 *g,struct r16_program *p){return lower19(g,p);}
""")
    abi=root/'native_modality_v16/abi'
    shared=work/'g19.so'
    subprocess.run(['cc','-std=c11','-O2','-fPIC','-shared','-fno-sanitize-recover=all',
                    '-fsanitize=undefined','-I',str(abi),str(src),str(abi/'vm.c'),'-o',str(shared)],check=True)
    fn=C.CDLL(str(shared)).compile
    fn.restype=C.c_int
    fn.argtypes=[C.POINTER(Graph),C.POINTER(Program)]

    def generate(actions):
        g=Graph()
        g.n=len(actions)
        for index,row in enumerate(actions):
            g.rows[index][:]=row
        p=Program()
        if fn(C.byref(g),C.byref(p)):
            return None
        return [list(p.rows[i]) for i in range(p.n)]
    return generate


class NativeGuest(unittest.TestCase):
    def test_lowering(self):
        with tempfile.TemporaryDirectory() as work:
            run=engines(Path(work))[0]
            generate=compile_subset(Path(work))
            verified=verify_panel(run)
            for name in verified:
                actions=verified[name]['actions']
                rows=generate(actions)
                self.assertIsNotNone(rows,name)
                for xs,s in cases():
                    actual=run(rows,xs,s)
                    self.assertLessEqual(actual[4],4096)
                    self.assertEqual(actual[:4],run(lower(actions),xs,s)[:4])

    def test_bad_calls_and_scopes(self):
        with tempfile.TemporaryDirectory() as work:
            generate=compile_subset(Path(work))
            acts=[list(row)+[0]*(6-len(row)) for row in dict(witnesses())['calls']]
            self.assertIsNotNone(generate(acts))
            for i,j,x in [(4,2,31),(4,3,0),(4,3,31),(4,2,-1),(0,2,0),(0,4,1),
                          (1,1,1),(3,1,0),(3,2,99),(3,0,0),(4,0,22)]:
                bad=[r[:] for r in acts]
                bad[i][j]=x
                self.assertIsNone(generate(bad),(i,j,x))
            self.assertIsNone(generate(acts[:-1]))
            self.assertIsNone(generate([]))


if __name__=='__main__':
    unittest.main()
