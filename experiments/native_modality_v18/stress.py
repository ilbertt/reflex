"""Additional independent controls, outside the preregistered benchmark."""
import ctypes
import json
import random
import sys
import tempfile
from pathlib import Path
from .diagnostics import evaluate, summarize
from .score import read
from ..native_modality_v17.corpus.build import engines


def audit(pairs, models, out):
    rng = random.Random(180181)
    data = read(pairs)
    tasks = {p['id']:p for p in data if p['split']=='test'}
    result = {}
    unavailable = set(read(models/'baseline/coverage.json')['unavailable_prefix'])
    with tempfile.TemporaryDirectory() as work:
        run, _, _ = engines(Path(work))
        lib = ctypes.CDLL(str(Path(work)/'machine.so'))
        for folder in sorted((models/'baseline').glob('*-structured')):
            preds = read(folder/'predictions.json')
            aligned = [evaluate(tasks[p['id']],p,'matched',run,lib)
                       for p in preds if p['id'] in tasks and p['id'] not in unavailable]
            result[folder.name] = summarize(aligned)
            print(folder.name,len(aligned),result[folder.name]['counts']['given_destinations'])
        path = models/'baseline/small-18-structured/predictions.json'
        witness = next(p for p in read(path) if p['id']=='test.sum_negative.5')
        code = witness['free'][0]
        assert witness['stopped'][0]
        train = [p for p in data if p['split']=='train']
        distance, nearest = min((sum(a!=b for a,b in zip(p['rows'],code)),p['id'])
                                for p in train if len(p['rows'])==len(code))
        assert distance>0
        lo,hi = -2**31,2**31-1
        cases = [[lo],[lo,-1],[hi,lo,hi],[],[lo]*64,[hi]*64,[lo+1,-1]]
        for k in range(4096):
            cases.append([rng.choice([lo,hi,-1,0,1]) if k%2 else rng.randint(-500,500)
                          for _ in range(k%65)])
        errors = 0
        for xs in cases:
            s = rng.randint(lo,hi)
            z = sum(x for x in xs if x<0)
            overflow = z<lo
            errors += overflow
            expected = (6 if overflow else 0,0 if overflow else z,s,xs)
            assert run(code,xs,s)[:4] == expected
        result['negative_sum'] = dict(rows=code,nearest=nearest,changed_rows=distance,
                                      cases=len(cases),overflow=errors)
        print(result['negative_sum'])
    out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
