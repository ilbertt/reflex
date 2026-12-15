"""Boat-only tests of the offline source generator and compiler."""
import unittest
from itertools import islice
from pathlib import Path
import tempfile

from reflex.graph import lower
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v19.bench import canonical
from ..native_modality_v19.guest.test_lower import compile_subset
from ..native_modality_v20.corpus import topology
from ..native_modality_v20.text_judge import body, run
from .generate import stream, FAMILIES
from .generator_compiler import compile_source, Unsupported
from .generator_layout import commute, relabel


MAX=2**31-1
MIN=-2**31


class Programs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work=tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.vm=staticmethod(engines(Path(work.name))[0])
        cls.resident=staticmethod(compile_subset(Path(work.name)))

    def test_rejections(self):
        for statement in ('import os', 'a = sum(xs)', 's = 2', 'xs[0] = 4',
                          'for i in range(s): a += 1', 'while 1: a += 2'):
            with self.assertRaises(Unsupported):
                compile_source(f'def solve(xs, s):\n    a = 0\n    {statement}\n    return a, s')

    def test_break_and_rollback(self):
        program="""def solve(xs, s):
    a = s
    for i in range(len(xs)):
        if xs[i] == 0:
            break
        if xs[i] != 1:
            a += xs[i]
    return a, a"""
        code=lower(compile_source(program))
        self.assertEqual(self.vm(code,[1,2,0,MAX],-1)[:4],(0,1,1,[1,2,0,MAX]))
        self.assertEqual(self.vm(code,[2,-2],MAX)[:4],(6,0,MAX,[2,-2]))

    def test_calls(self):
        program="""def solve(xs, s):
    a = abs(s)
    return a * a, a"""
        for outline in (False,True):
            graph=compile_source(program,outline)
            self.assertEqual(sum(op[0]==22 for op in graph),2+int(outline))
            for code in (lower(graph), self.resident(graph)):
                self.assertEqual(self.vm(code,[],-7)[:4],(0,49,7,[]))
                for s in (MIN, MAX, -50000):
                    self.assertEqual(self.vm(code,[],s)[:4],(6,0,s,[]))

    def test_triangles_and_composition(self):
        tri="""def solve(xs, s):
    a = 0
    for i in range(len(xs)):
        for j in range(i):
            a += xs[i] - xs[j]
    return a, s"""
        twice="""def solve(xs, s):
    a = 0
    for i in range(len(xs)):
        a += xs[i]
    b = 0
    for j in range(len(xs)):
        if xs[j] < a:
            b += 1
    return b, b"""
        self.assertEqual(self.vm(lower(compile_source(tri)),[1,4,6],2)[:4],
                         (0,10,2,[1,4,6]))
        self.assertEqual(self.vm(lower(compile_source(twice)),[1,4,-2],2)[:4],
                         (0,2,2,[1,4,-2]))

    def test_stream(self):
        rows=list(islice(stream(),256))
        self.assertEqual(rows[:25],list(islice(stream(21),25)))
        self.assertNotEqual(rows[:25],list(islice(stream(22),25)))
        self.assertEqual({r['family'] for r in rows},set(FAMILIES))
        self.assertGreater(len({topology(r['actions']) for r in rows}),10)
        for row in rows:
            graph=row['actions']
            renamed=relabel(graph)
            self.assertLessEqual(len(graph),96)
            self.assertNotEqual(graph,renamed)
            self.assertEqual(canonical(graph),canonical(renamed))
            self.assertEqual(graph,relabel(renamed))
            code=lower(graph)
            self.assertEqual(code,lower(renamed))
            resident=self.resident(graph)
            self.assertIsNotNone(resident)
            swapped=lower(commute(graph))
            source=body(row['source'])
            cases=[([],0),([1],-1),([MIN,MAX],MIN),([MAX,1,-1],MAX),
                   ([2,-1,0,5,2],2),([0,0],-4),([1]*64,1)]
            for xs,s in cases:
                expected=run(source,xs,s)
                for variant in (code,resident,swapped):
                    self.assertEqual(self.vm(variant,xs,s)[:4],expected,row['request'])
