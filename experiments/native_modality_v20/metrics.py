"""Compress locked per-task results. Never call this module during generation."""
from pathlib import Path
import sys
import hashlib
from collections import Counter

from reflex.regions import build
from .corpus import topology
from ..native_modality_v19.judge import read,save,paired

MAIN='primary/neural_feedback.json'
BASE='base/feedback.json'


def reduce(root,guest,out):
    d=root/'trials'
    full=read(d/'audit.json')
    summary=read(d/'summary.json')
    controls=read(root/'outputs/control-scores.json')
    tests={r['id']:r for r in read(root/'preflight/sealed/private.json')}
    group=lambda label:[i for i,t in tests.items() if t['cohort'] in label]
    ids=group('BC')
    short=lambda name:name.replace('.json','')
    slim={}
    for name,s in summary.items():
        slim[short(name)]={k:{m:v for m,v in rec.items() if m in
            ('correct','n','wrong','abstain','coverage','capped_mean','unique_new_shapes')}
            for k,rec in s.items()}
        for k in ('B','ABCDE'):
            slim[short(name)][k].update(s[k])
    def success(results):
        return {i:r['status']=='correct' for i,r in results.items()}
    def comp(a,b,gs):
        return paired({i:a[i] for i in gs},{i:b[i] for i in gs})
    primary=success(full[MAIN])
    baseline=success(full[BASE])
    both={}
    denom={}
    for name,rows in controls['rows'].items():
        ok=success(rows)
        both[name]={k:comp(primary,ok,group(k)) for k in ('B','BC','ABCDE')}
        if name in ('stock','adapted','coder','strong'):
            for k in ('B','BC','ABCDE'):
                cohort=group(k)
                both[name][k]['cross']=dict(Counter(
                    ('both' if ok[i] else 'native') if primary[i] else ('text' if ok[i] else 'neither')
                    for i in cohort))
                both[name][k]['one_shot']=dict(Counter(
                    ('both' if ok[i] else 'native') if full[MAIN][i]['first']==1 else
                    ('text' if ok[i] else 'neither') for i in cohort))
    for k in ('B','BC','ABCDE'):
        attainable=[i for i in group(k) if any(success(controls['rows'][n])[i]
                    for n in ('stock','adapted','coder','strong'))]
        denom[k]=dict(tasks=len(attainable),native=sum(primary[i] for i in attainable),
                      base=sum(baseline[i] for i in attainable))
    def score(family,size,seed):
        name=family+str(size)+'-'+str(seed)+'/neural_feedback.json'
        return success(full[MAIN if family=='high' and size==256 and seed==20 else name])
    factor={}
    for count in (64,256):
        for seed in (20,30,40):
            lo,hi=[score(k,count,seed) for k in ('low','high')]
            factor[f'{count}-{seed}']=dict(low=sum(lo[i] for i in ids),high=sum(hi[i] for i in ids),
                                             paired=comp(hi,lo,ids))
    diffs=[sum(int(score('high',n,s)[i])-int(score('low',n,s)[i])
            for n in (64,256) for s in (20,30,40))/6 for i in ids]
    import random
    rng=random.Random(20)
    draws=sorted(sum(rng.choices(diffs,k=len(ids)))/len(ids) for _ in range(4000))
    factor['pooled']=dict(delta=sum(diffs)/len(ids),interval95=[draws[100],draws[-101]])
    details={}
    for i,r in full[MAIN].items():
        details[i]=dict(cohort=tests[i]['cohort'],status=r['status'],novel=r['novel'],
                        first=r['first'],selected=r['selected'])
    fits=read(root/'fit/fits.json')
    after=read(root/'fit/after.json')
    assert after==read(root/'outputs/controls/stock.json')
    original=read(root/'fit/high256-20.json')
    repeated={}
    for name in ('reload','repeat'):
        new=read(root/f'fresh/{name}.json')
        repeated[name]=sum(original[i]['logits']==new[i]['logits'] for i in original)
    repeated['same_adapter']=read(root/'fresh/repeat-fit.json')['sha256']==fits['high256-20']['sha256']
    controls_short={k:{s:{field:r[field] for field in ('n','correct','wrong','abstain','coverage',
        'v19_correct','public_status') if field in r} for s,r in v.items() if s!='all'}
        for k,v in controls['metrics'].items()}
    report=dict(design=read(root/'preflight/train/design.json'),arms=slim,controls=controls_short,
                text_solvable=denom,versus_controls=both,diversity=factor,
                versus_feedback={k:comp(primary,baseline,group(k)) for k in ('B','BC','ABCDE')},
                selected=details,guest=read(guest/'live20/summary.json'),fits=fits,
                replacement=read(root/'fit/repair-fit.json'),repeated=repeated,
                preserved_text=len(after),calibration=read(root/'cal14/score.json')['metrics'])
    save(out,report)
    for k,v in slim.items():
        print(k,*[v[c]['correct'] for c in ['A','B','C','D','E','strict','BC','ABCDE']],
              v['ABCDE']['wrong'],v['ABCDE']['unique_new_shapes'])
    print(denom,factor['pooled'],report['versus_feedback'],repeated)


if __name__=='__main__':
    reduce(*map(Path,sys.argv[1:]))
