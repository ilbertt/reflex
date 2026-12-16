"""Compute field, stability and first-error summaries from archived predictions."""
from collections import Counter
import math
from pathlib import Path
import sys
from ..native_modality_v19.judge import read,save
from ..native_modality_v22.representation import encode
from .score import primitive
from .plans import CENTRAL,SEEDS
from .fields import group


def stats(lab,gen,study):
    test=read(lab/'test.json')
    decisions=read(study/'decisions.json')
    teach={}
    training={}
    for arm in CENTRAL:
        for seed in SEEDS:
            name=f'{arm}-{seed}'
            m=read(gen/name/'metadata.json')
            norms=[v[3] for v in m['loss']]
            assert all(math.isfinite(x) for x in norms)
            training[name]=dict(seconds=m['seconds'],parameters=m['parameters'],
                 final_loss=m['loss'][-1][2],peak_sampled_norm=max(norms),
                 clipped_samples=sum(x>1 for x in norms),samples=len(norms),
                 fields=next((x[-1] for x in reversed(m['loss']) if x[1]=='T3'),{}),
                 exposure=m.get('exposure',m.get('updates')))
        if arm=='A':
            data=read(gen/'fields/A-T3.json')
            pred=read(gen/'translation/A-23-test.json')
            counts=Counter()
            for row in test:
                p=pred[row['id']]
                gold=encode(row['actions'],'R2')+[[0]*6]
                tape=p['tape']+([[0]*6] if p['stopped'] else [])
                counts['operations']+=len(gold)
                counts['matches']+=sum(a[0]==b[0] for a,b in zip(gold,tape))
            teach['A-T3']=dict(teacher={k:[sum(v[k][i] for v in data.values()) for i in (0,1)]
                                        for k in ('fields','op')},free=counts)
            continue
        for task in ('T3','T7')+(('T1','R1','R2','R3') if arm=='D' else ()):
            key=arm+'-'+task
            path=(f'translation/{arm}-23-test' if task=='T3' else
                  f'direct/{arm}-23-test' if task=='T7' else 'guided/'+task)
            output=read(gen/(path+'.json'))
            forced=read(gen/f'fields/{key}.json')
            if key=='D-T3':
                assert forced==read(gen/'guided/teacher.json')
            assert len(output)==len(forced)==len(test)
            teach[key]={}
            for condition,records in [('teacher',forced),('free',output)]:
                fields=primitive(test,records)['fields']
                count=sum(v['total'] for v in fields.values())
                matches=sum(v['matches'] for v in fields.values())
                teach[key][condition]=dict(fields=fields,all=[matches,count])
    selected=read(study/'metrics.json')['selected']
    pred=read(gen/f'translation/{selected}-test.json')
    by_level=[]
    for level in range(8):
        rows=[r for r in test if r['level']==level]
        tally=Counter()
        for r in rows:
            i=r['id']
            t=r['tape']
            p=pred[i]['tape']
            if decisions[selected][i]['ok']:
                tally['correct']+=1
                continue
            j=next((k for k,g in enumerate(t) if k>=len(p) or p[k]!=g),len(t))
            tally[group(t[j]) if j<len(t) else 'stop']+=1
        by_level.append(tally)
    return dict(first_difference=by_level,training=training,primitives=teach)


if __name__=='__main__':
    lab,gen,study=map(Path,sys.argv[1:])
    save(study/'detail.json',stats(lab,gen,study))
