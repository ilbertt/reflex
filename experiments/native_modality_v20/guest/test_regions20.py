"""Boat. Exercise every resident vector, independent emitter and guest lowering."""
import ctypes as C
from pathlib import Path
import subprocess
import tempfile
import unittest

from ...native_modality_v19.guest.test_lower import Graph, compile_subset
from reflex.graph import lower
from reflex.regions import build, ARITIES
from itertools import product


class Resident(unittest.TestCase):
    def test_all_vectors(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            lower_c = compile_subset(folder)
            src = folder/'g20.c'
            src.write_text("""
#include <string.h>
struct graph19 {int version,generation,n,rows[96][6],confirm[8];};
enum {N19=96};
#include "regions20.inc"
int candidate(int id,struct graph19 *g){
    int v[8];
    decode20(id,v);
    return build20(g,v);
}
""")
            lib = folder/'g20.so'
            subprocess.run(['cc','-std=c11','-shared','-fPIC','-O2','-Wall','-Werror',
                            '-fsanitize=undefined','-fno-sanitize-recover=all','-I',
                            str(Path(__file__).parent),str(src),'-o',str(lib)],check=True)
            fn = C.CDLL(str(lib)).candidate
            fn.argtypes = [C.c_int,C.POINTER(Graph)]
            fn.restype = C.c_int
            vectors = product(*map(range, ARITIES))
            admitted = 0
            for key, v in enumerate(vectors):
                g = Graph()
                bad = fn(key, C.byref(g))
                try:
                    actions = build(v)
                    lower(actions)
                except ValueError:
                    self.assertTrue(bad or lower_c([list(row) for row in g.rows[:g.n]]) is None, v)
                    continue
                self.assertFalse(bad, v)
                self.assertEqual(actions, [list(row) for row in g.rows[:g.n]], v)
                self.assertIsNotNone(lower_c(actions), v)
                admitted += 1
            self.assertEqual(key+1, 21600)
            self.assertGreater(admitted, 0)
            print('admitted', admitted, 'of', key+1)
