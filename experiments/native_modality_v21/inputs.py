"""Boat steward. Transfer projections separately, never a complete source tree."""
from pathlib import Path
import sys
from ..native_modality_v19.judge import read,save
from ..native_modality_v19.record import engines
from ..native_modality_v20.trial import conduct
from reflex.regions import build
import tempfile


def project(training,public,out):
    out.mkdir()
    fit=out/'train'
    fit.mkdir()
    for k in ('wide','narrow','dev'):
        rows=read(training/(k+'.json'))
        keys=('id','request') if k=='dev' else ('id','request','actions','labels','source')
        save(fit/(k+'.json'),[{field:r[field] for field in keys} for r in rows])
    for field in ['request','paraphrase']:
        folder=out/field
        folder.mkdir()
        save(folder/'prompts.json',[dict(id=r['id'],request=r[field]) for r in read(public)])


def old(public,scores,out):
    tasks=[{k:r[k] for k in ('id','request','public')} for r in read(public)]
    with tempfile.TemporaryDirectory() as folder:
        _,run,tape=engines(Path(folder))
        logs=conduct('neural_feedback',tasks,run,tape,predictions=read(scores))
    out.mkdir()
    save(out/'v20.json',{i:[dict(actions=build(a['v'])) for a in r['attempts']]
                         for i,r in logs.items()})
    save(out/'trace.json',logs)


if __name__=='__main__':
    {'project':project,'old':old}[sys.argv[1]](*map(Path,sys.argv[2:]))
