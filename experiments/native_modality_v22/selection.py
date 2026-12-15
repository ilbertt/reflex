"""Development-only model decisions on Boat. No final references."""
from pathlib import Path
import sys
import tempfile
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v19.judge import save,read
from ..native_modality_v21.judge import _one
from reflex.graph import inspect_graph


def metrics(vm,dev,pred):
    assert {t['id'] for t in dev}==set(pred)
    wins=valid=0
    for t in dev:
        item=pred[t['id']]
        got=_one(vm,item,t['public']+t['hidden'])
        wins+=int(got[0])
        if 'actions' in item:
            valid+=int(item['stopped'] and not inspect_graph(item['actions'])['errors'])
        else:
            valid+=int(not got[1].startswith(('unsupported','runtime','malformed')))
    return [wins,valid]


def select(dev,folder,out):
    rows=read(dev)
    report={}
    with tempfile.TemporaryDirectory() as tmp:
        vm=engines(Path(tmp))[0]
        for f in sorted(folder.iterdir()):
            if (f/'w0.json').exists():
                report[f.name]=dict(score=metrics(vm,rows,read(f/'w0.json')))
            if (f/'development.json').exists():
                meta=read(f/'metadata.json')
                report[f.name]=dict(score=metrics(vm,rows,read(f/'development.json')),
                    seconds=meta['seconds'],peak=meta['peak_bytes'],steps=meta['steps'],
                    seen=meta['seen'],loss=meta['loss'][-1],rep=meta['representation'],semantic=meta['semantic'])
    if 'tmedium' in report:
        choice=max(('tmedium','tsmall'),key=lambda n:report[n]['score'][0])[1:]
    else:
        choice=max(report,key=lambda n:(*report[n]['score'],report[n]['rep']=='R2',report[n]['semantic']))
    print(choice,report)
    save(out,dict(choice=choice,results=report))


if __name__=='__main__':
    select(*map(Path,sys.argv[1:]))
