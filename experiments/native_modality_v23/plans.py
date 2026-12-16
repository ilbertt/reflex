"""Generate immutable per-stage schedules. Choice is made on Boat."""
from pathlib import Path
import sys
from ..native_modality_v19.judge import save

SEEDS=(23,33,43)
CENTRAL=('A','B','C','D','E','F','random')


def schedule(d):
    d.mkdir()
    save(d/'pilot.json',[dict(name='stock-'+model,arm='G',model=model)
                         for model in ('small','medium')])
    for model in ('small','medium'):
        save(d/(model+'-recall.json'),[dict(name=f'{arm}-recall-{n}',arm=arm,size=n,
              steps=steps,batch=min(16,n),overfit=True,model=model)
              for n,steps in ((1,64),(16,192),(128,384)) for arm in ('D','A')])
        save(d/(model+'-fits.json'),[dict(name=f'{arm}-{seed}',arm=arm,seed=seed,model=model)
              for arm in CENTRAL for seed in SEEDS])


if __name__=='__main__':
    schedule(Path(sys.argv[1]))
