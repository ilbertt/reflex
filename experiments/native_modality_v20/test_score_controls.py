"""Only offline control scoring and phase separation. No model or final tasks."""
import json
from pathlib import Path
import tempfile
import unittest

from .score_controls import evaluate
from ..native_modality_v19.judge import read


class Offline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.inputs = self.root/'inputs'
        self.inputs.mkdir()
        self.public = self.root/'public.json'
        self.lock = self.root/'chosen'
        self.private = self.root/'private.json'
        self.out = self.root/'result.json'
        self.args = (self.public,self.inputs,self.lock)
        self.task = dict(id='sample',request='sum',public=[[[1,2],4,3,4]])
        self.public.write_text(json.dumps([self.task]))
        self.private.write_text(json.dumps([dict(self.task,cohort='K',hidden=[
            [[],0,0,0], [[2147483647,1,-1],1,None,1]])]))

    def test_selection_replay(self):
        # The second solution repairs the first, but the first passed public.
        # Neither the better rank nor the old interpreter may change selection.
        source = ['def solve(xs,s): return 3,s','def solve(xs,s): return sum(xs),s',
                  'open("out")']
        path = self.inputs/'stock.json'
        path.write_text(json.dumps([dict(id='sample',text=source)]))
        evaluate(*self.args)
        self.assertNotIn('hidden', (self.lock/'controls.json').read_text())
        evaluate(*self.args,self.private,self.out)
        row = read(self.out)['rows']['stock']['sample']
        self.assertEqual(row['selected'],1)
        self.assertEqual(row['correct_ranks'],[2])
        self.assertEqual(row['status'],'wrong')
        self.assertEqual(row['v19']['hidden']['2'],'wrong')
        self.assertEqual(row['public_status'][-1],'unsupported/signature')
        with self.assertRaises(FileExistsError):
            evaluate(*self.args)
        path.write_text(path.read_text()+' ')
        with self.assertRaisesRegex(ValueError,'changed inputs'):
            evaluate(*self.args,self.private,self.root/'second.json')

    def test_native_and_bank(self):
        # Guest-independent constant graph, intentionally overfits public.
        graph = [[22,0,1,0,0,0],[23,0,0,0,0,0],[24,0,1,0,0,0],
                 [5,1,3,0,0,0],[13,1,0,0,0,0]]
        candidate = dict(actions=graph, stopped=False)
        (self.inputs/'pointer.json').write_text(json.dumps([dict(id='sample',candidates=[candidate])]))
        (self.inputs/'history.json').write_text(json.dumps([
            dict(id='memory',request='sum',actions=graph)]))
        evaluate(*self.args)
        evaluate(*self.args,self.private,self.out)
        stats = read(self.out)['metrics']
        self.assertEqual(stats['pointer']['K']['abstain'],1)
        self.assertEqual(stats['pointer']['K']['public_calls'],0)
        self.assertEqual(stats['retrieval']['K']['wrong'],1)
        self.assertEqual(stats['deterministic']['K']['wrong'],1)
        self.assertEqual(stats['composition']['K']['abstain'],1)

    def test_private_guard(self):
        row = read(self.private)[0]
        self.public.write_text(json.dumps([dict(row,cohort='B')]))
        with self.assertRaisesRegex(ValueError,'only calibration'):
            evaluate(*self.args)
