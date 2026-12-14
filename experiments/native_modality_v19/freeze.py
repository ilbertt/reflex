"""Audit alternative layouts, label exact transitions and pin GPU inputs on Boat."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile

from reflex.graph import lower
from .record import record
from .verify import relabel
from .judge import read, save
from ..native_modality_v17.corpus.build import engines


def freeze(d):
    data = read(d/'pairs.json')
    assert len(set(r['id'] for r in data)) == len(data)
    assert read(d/'verification.json')['ok']
    layouts = {}
    changed = 0
    with tempfile.TemporaryDirectory() as work:
        run,_,_=engines(Path(work))
        for index,t in enumerate(data):
            if t['split']!='train':
                continue
            variant=relabel(t['actions'],19000+index)
            rows=lower(variant)
            for x,s,*expected in t['public']+t['hidden']:
                assert list(run(rows,x,s)[:4])==expected,t['id']
            layouts[t['id']]=variant
            changed+=rows!=t['rows']
    assert len(layouts)>=128
    save(d/'layouts.json',layouts)
    record(data,d)
    assert read(d/'record.json')['faults']>0
    report=dict(layouts=len(layouts),changed_executable=changed,files={})
    for name in ('pairs','effects','layouts'):
        path=d/(name+'.json')
        report['files'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    save(d/'freeze.json',report)
    print(json.dumps(report))


if __name__=='__main__':
    freeze(Path(sys.argv[1]))
