"""Original 1.5B translator on the first 1, 16 and 128 of its actual v22 pairs."""
from pathlib import Path
import tempfile
import sys
from ..native_modality_v19.judge import read,save
from ..native_modality_v21.corpus import CASES
from ..native_modality_v20.text_judge import body,run
from ..native_modality_v17.corpus.build import engines


def prepare(prior,out):
    base=prior/'original/balanced/train'
    ids=read(base/'broad.json')[:128]
    bank={r['id']:r for r in read(base/'records.json')}
    rows=[bank[k] for k in ids]
    out.mkdir()
    save(out/'records.json',rows)
    save(out/'broad.json',ids)
    save(out/'dev.json',[dict(id=r['id'],source=r['source']) for r in rows[:1]])
    save(out/'plan.json',[dict(name=f'micro-{n}',arm='A',size=n,model='medium',
        steps=steps,batch=min(n,16),seed=22,overfit=True) for n,steps in ((1,64),(16,192),(128,384))])


def score(data,gen):
    from .score import judge,summary
    rows=read(data/'records.json')
    for r in rows:
        code=body(r['source'])
        r.update(public=[],hidden=[],level=8)
        for xs,s in CASES:
            rc,y,st,after=run(code,xs,s)
            assert rc in (0,6) and after==xs
            r['hidden'].append([xs,s,None if rc else y,st])
    with tempfile.TemporaryDirectory() as work:
        vm=engines(Path(work))[0]
        return {str(n):summary(rows[:n],judge(vm,rows[:n],read(gen/f'micro-{n}/recall.json')))
                for n in (1,16,128)}


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare(*map(Path,sys.argv[2:]))
    else:
        save(sys.argv[4],score(*map(Path,sys.argv[2:4])))
