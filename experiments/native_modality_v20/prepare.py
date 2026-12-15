"""Build the separate RunPod inputs on Boat. Never copy a sealed reference."""
import hashlib
from pathlib import Path
import shutil
import sys
import tempfile

from ..native_modality_v19.judge import read,save
from ..native_modality_v17.corpus.build import engines
from .execute import verify_repairs,observe
from ..native_modality_v19.record import engines as traced
from .corpus import topology
from reflex.regions import build


def redacted(rows):
    return [{k:r[k] for k in ('id','request','public')} for r in rows]


def inputs(pilot,base,out):
    out.mkdir()
    for arm in ('low','high','dev'):
        rows=read(pilot/'train'/f'{arm}.json')
        if arm=='dev':
            rows=redacted(rows)
        else:
            rows=[dict(id=r['id'],request=r['request'],v=r['v']) for r in rows]
        save(out/f'{arm}.json',rows)
    save(out/'calibration.json',redacted(read(pilot/'sealed/calibration.json')))
    public=read(pilot/'sealed/public.json')
    assert all(set(r)=={'id','request','public'} for r in public)
    save(out/'public.json',public)
    for name,file in [('adapted','text/small-19-text'),('pointer','models/pointer-19'),
                      ('combined','models/combined-19')]:
        shutil.copyfile(base/'data'/file/'adapter.safetensors',out/(name+'.safetensors'))
    save(out/'checksums.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()})


def repairs(pilot,preds,out):
    out.mkdir()
    dev=read(pilot/'train/dev.json')
    items=read(preds)
    starts={i:[max(range(len(a)),key=a.__getitem__) for a in rec['logits']]
            for i,rec in items.items()}
    with tempfile.TemporaryDirectory() as work:
        vm,run,tape=traced(Path(work))
        candidates=list(verify_repairs(dev,starts,vm))
        rows={r['id']:r for r in dev}
        eligible=[]
        for r in candidates:
            if topology(r['failed'])==topology(r['repaired']):
                continue
            r['obs']=observe(run,tape,rows[r['id']]['public'],r['start'])
            eligible.append(r)
        save(out/'episodes.json',[dict(id=r['id'],start=starts[r['id']],
             obs=observe(run,tape,r['public'],starts[r['id']])) for r in dev])
        save(out/'verified.json',eligible)
        save(out/'training.json',[{k:r[k] for k in ('id','start','target','obs')} for r in eligible])
        print(len(candidates),'nonlocal failures',len(eligible),'changed topology',
              len({topology(r['failed']) for r in eligible}),'source shapes')


if __name__=='__main__':
    {'inputs':inputs,'repairs':repairs}[sys.argv[1]](*map(Path,sys.argv[2:]))
