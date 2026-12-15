import unittest

from .text_judge import check
from ..native_modality_v18.bench import text_run


class DiagnosticCases(unittest.TestCase):
    def test_intermediate(self):
        cases = [[[2147483647,1,-1],5,None,5]]
        for arg in ('xs','x for x in xs'):
            source = f'def solve(xs,s): return sum({arg}),s'
            self.assertEqual(check(source,cases),(1,'correct'))
            self.assertEqual(text_run(source,*cases[0][:2])[0],0)

    def test_early(self):
        source = """def solve(xs, s):
    n = 0
    for i, x in enumerate(xs):
        if x == 0:
            break
        if x < 0:
            continue
        n += x
    return n, s"""
        cases = [[[-3,1,2,0,9],-4,3,-4],[[],1,0,1]]
        self.assertEqual(check(source,cases),(2,'correct'))
        self.assertEqual(text_run(source,*cases[0][:2])[0],-1)

    def test_invalid(self):
        for statement in ('import os','return xs.pop(), s','while 1: a = 0','return 2'):
            self.assertTrue(check('def solve(xs,s): '+statement,[[[1],0,1,0]])[1].startswith('unsupported/'))
