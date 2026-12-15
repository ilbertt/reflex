"""Steward-only crossed split, operation and exposure audits."""
from pathlib import Path
from collections import Counter
import sys
from .interventions import audit
from .data import profile
from ..native_modality_v19.judge import read,save
from ..native_modality_v21.corpus import identify,normalized


def overlap(folder,sealed,out):
    rows=read(sealed/'private.json')
    train=folder/'train'
    bank={r['id']:r for r in read(train/'records.json')}
    report={}
    for name in ('left','right','broad','narrow','main'):
        ids=read(train/('broad.json' if name=='main' else name+'.json'))
        subset=[bank[i] for i in (ids[:4000] if name=='main' else ids)]
        records=audit(subset,rows)
        assert not any(v['exact'] or v['normalized'] or v['strings'] for v in records.values())
        shapes=Counter(identify(r['actions'])['flow'] for r in subset)
        for t in rows:
            info=records[t['id']]
            if t['cohort']=='C':
                assert not info['control_topology']
            if t['cohort']=='D':
                assert not info['family']
            info['traces']=shapes[identify(t['actions'])['flow']]
        # Distinct normalized texts measure wording coverage, not independence.
        words=Counter(normalized(w) for t in subset for w in t['words'])
        report[name]=dict(matches=records,n=len(subset),phrases=len(words),counts={
             k:sum(int(v[k]) for v in records.values()) for k in next(iter(records.values())) if k!='traces'})
    for c in 'AB':
        tally=Counter()
        for r in rows:
            if r['cohort']!=c:
                continue
            pair=tuple(report[arm]['matches'][r['id']]['traces'] for arm in ('left','right'))
            tally[pair]+=1
        assert tally=={(64,0):8,(0,64):8}
    cells=read(folder/'design.json')['cells']
    p,q=[cells[arm]['operations'] for arm in ('left','right')]
    report['operations_total_variation']=sum(abs(p.get(k,0)/sum(p.values())-q.get(k,0)/sum(q.values()))
                                         for k in set(p)|set(q))/2
    save(out,report)
    print(report['operations_total_variation'])
    for k in ('left','right','broad','narrow','main'):
        print(k,report[k]['counts'])


if __name__=='__main__':
    overlap(*map(Path,sys.argv[1:]))
