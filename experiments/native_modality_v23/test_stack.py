"""Differential checks run on Boat."""
from pathlib import Path
import tempfile
import unittest

from reflex.graph import lower
from ..native_modality_v17.corpus.build import engines
from .generate import verify,cases,program
from .machine import graph,typed,untyped
from .ladder import encode,normalize,prefix,unprefix
from .oracle import execute


class Stack(unittest.TestCase):
    def test_formal_names_are_not_semantics(self):
        from .source import check
        x='def solve(old_xs, old_s):\n    return len(old_xs)-old_s, old_s'
        self.assertEqual(check(x,[[[1,2],7,-5,7]]),(1,'correct'))
        self.assertNotEqual(check(x.replace('len(old_xs)','len(xs)'),[[[1,2],7,-5,7]])[0],1)
        self.assertNotEqual(check(x.replace('-old_s','+old_s'),[[[1,2],7,-5,7]])[0],1)

    def test_order_and_control(self):
        rows=[
            ['return s - len(xs), s'],
            ['return s < len(xs), s'],
            ['a = abs(s)','if a > 2:','    return a, s','return 2, s'],
            ['a = 0','for i in range(len(xs)):','    if xs[i] == 3:',
             '        break','    a = a - xs[i]','return a, a'],
            ['a = s','for i in range(len(xs)):','    for j in range(i):',
             '        a += xs[i] - xs[j]','return a, a'],
            ['if not (s < 0) and (len(xs) != 0):','    return 1, s','return 0, s']]
        with tempfile.TemporaryDirectory() as work:
            vm=engines(Path(work))[0]
            for lines in rows:
                verify(vm,dict(source=program(lines)),cases())

    def test_rollback(self):
        tape=encode(program(['a = s + 1','return a - 1, a']))
        self.assertIsNone(execute(tape,[],2147483647))
        self.assertEqual(execute(tape,[],2),(2,3))
        with tempfile.TemporaryDirectory() as work:
            vm=engines(Path(work))[0]
            self.assertEqual(tuple(vm(lower(graph(tape)),[3],2147483647)[:4]),(6,0,2147483647,[3]))

    def test_liveness(self):
        for tape in ([],[1,28],[3,1,28],[7,1,28],[1,1,28,1],[27,1,1,28],
                     [1,1,0,28],[1,True,28],[1,48,28],[1,1,23,1,1,28],[1]*97):
            with self.assertRaises(ValueError):
                graph(tape)
        tape=[1,2,11,1,28]
        self.assertEqual(execute(tape,[8,1],11),(9,11))
        self.assertEqual(execute([2,1,11,1,28],[8,1],11),(-9,11))
        record=typed(tape)
        record[2][-1].reverse()
        with self.assertRaises(ValueError):
            untyped(record)

    def test_source_is_data(self):
        bad=['return __import__("os"), s','return 16, s','return a, s','s = 0\n    return 0,s']
        for line in bad:
            with self.assertRaises(ValueError):
                encode(program([line]))
