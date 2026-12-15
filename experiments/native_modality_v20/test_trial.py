"""Integration checks to run on Boat before opening the final panel."""
import tempfile
from pathlib import Path
import unittest

from reflex.regions import build
from ..native_modality_v19.record import engines
from ..native_modality_v19.judge import read
from .corpus import design, generate, key, novelty, task, topology
from .execute import observe, neighbors
from .trial import conduct
from .score import replay


class Trials(unittest.TestCase):
    def test_matched(self):
        excluded = [key(v) for v in design([])[0][:30]]
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            import json
            (folder/'blocked.json').write_text(json.dumps(excluded))
            generate(folder/'blocked.json',folder/'data')
            stats = read(folder/'data/design.json')
            for n in ('','64'):
                self.assertEqual(stats['low'+n]['fields'],stats['high'+n]['fields'])
            low,high,dev = design(excluded)
            self.assertEqual([len(low),len(high),len(dev)],[256,256,192])
            for group in (low,high,dev):
                self.assertEqual(len(group),len(set(map(tuple,group))))
                self.assertFalse(any(novelty(v) or key(v) in excluded for v in group))

    def test_topology(self):
        v = [0]*8
        shape = topology(build(v))
        self.assertEqual(shape,topology(build([2,0,0,1,1,2,0,1])))
        self.assertNotEqual(shape,topology(build([0,2,0,0,0,0,0,0])))
        self.assertNotEqual(shape,topology(build([0,0,0,0,0,0,2,0])))
        self.assertEqual(len(set(neighbors(v))),21)

    def test_observe(self):
        with tempfile.TemporaryDirectory() as work:
            vm,traced,tape = engines(Path(work))
            v = (0,0,0,0,0,0,0,0)
            r = task(list(v),'alpha')
            obs = observe(traced,tape,r['public'],v)
            self.assertEqual(obs['passcount'],6)
            self.assertTrue(obs['branches'])
            q = {k:r[k] for k in ('id','request','public')}
            for arm in ('simple','feedback','frontier'):
                record = conduct(arm,[q],traced,tape)['alpha']
                self.assertEqual(len(record['attempts']),64)
                result = replay(vm,r,record,dict(dep=set(),flow=set()))
                self.assertEqual(result['status'],'correct')
                self.assertEqual(result['costs']['public_queries'],384)
            with self.assertRaises(AssertionError):
                conduct('simple',[r],traced,tape)
