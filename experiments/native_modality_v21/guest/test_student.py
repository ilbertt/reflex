"""Boat checks of v21 guest admission examples against the compiled R16 ABI."""
from pathlib import Path
import ctypes as C
import subprocess
import tempfile
import unittest

from reflex.regions import build
from ...native_modality_v16.study.oracle import Program
from ...native_modality_v19.guest.test_lower import compile_subset
from ...native_modality_v17.corpus.build import engines
from .live import EXTRA

ROOT = Path(__file__).resolve().parent


class ChallengeCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        work=Path(tmp.name)
        cls.guest=staticmethod(compile_subset(work))
        cls.vm=staticmethod(engines(work)[0])
        src=(ROOT/'program21.inc').read_text()
        begin=src.index('static void observe21(')
        end=src.index('struct trial21 {')
        (work/'probe.c').write_text('#include <string.h>\n#include "vm.h"\n'+
            src[begin:end].replace('static void observe21','void observe21'))
        abi=ROOT.parents[1]/'native_modality_v16/abi'
        out=work/'probe.so'
        subprocess.run(['cc','-std=c11','-O2','-Wall','-Werror','-shared','-fPIC',
                        '-I',str(abi),str(work/'probe.c'),str(abi/'vm.c'),'-o',str(out)],check=True)
        cls.observe=C.CDLL(str(out)).observe21
        cls.observe.argtypes=[C.POINTER(Program),C.c_int,C.POINTER(C.c_int)]
        cls.observe.restype=None

    def replies(self,v):
        rows=self.guest(build(v))
        program=Program()
        program.n=len(rows)
        for i,row in enumerate(rows):
            program.rows[i][:]=row
        values=[]
        for j,(xs,s) in enumerate(EXTRA):
            r=(C.c_int*3)()
            self.observe(C.byref(program),j,r)
            self.assertEqual(tuple(r),self.vm(rows,xs,s)[:3])
            values.append(list(r))
        return values

    def test_prerequisite(self):
        length=[0,0,0,1,0,0,0,0]
        twice=[0,0,1,1,0,2,0,0]
        for xs,s in [([2,-3,4,0],5),([],-2),([3,6,0,-1],1)]:
            outputs=[self.vm(self.guest(build(v)),xs,s)[:3] for v in (length,twice)]
            self.assertEqual(outputs[0],outputs[1])
        self.assertEqual(self.replies(length)[0],[0,1,-1])
        self.assertEqual(self.replies(twice)[0],[0,0,-1])

    def test_count_or_square(self):
        self.assertEqual(self.replies([0,0,3,1,0,0,0,1])[1],[0,3,3])
        self.assertEqual(self.replies([0,0,3,1,0,0,2,1])[1],[0,9,9])

    def test_checked_intermediate(self):
        self.assertEqual(self.replies([0,0,0,0,0,0,1,0])[2],[6,0,3])
        self.assertEqual(self.replies([0,0,0,0,1,0,1,0])[2],[0,2147483647,3])
        self.assertEqual(self.replies([0,0,0,0,0,0,1,1])[5],[6,0,0])
