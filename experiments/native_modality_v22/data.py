"""Boat data steward. No final examples or references sent to training."""
from collections import Counter,defaultdict
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import random
import re
import sys
import tempfile
from reflex.graph import lower
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v19.judge import read,save
from ..native_modality_v21.corpus import CASES,key,identify,normalized
from .representation import survey

# Observable relationships only. These inputs are separate from scoring.
ANCHORS=[([2,-1,2,0],3),([5,5,2],5),([-3,1,0,-4],-1),([1,2,3],7),
         ([0,-2,3,0],-3),([-4,2,-2],4),([7,1,7],-2),([3,2,1,-1],0)]


def contract(vm,g):
    code=lower(g)
    values=[]
    def bucket(x):
        return 0 if x<-15 else 32 if x>15 else x+16
    for xs,s in ANCHORS:
        rc,y,t,a,_=vm(code,xs,s)
        if a!=xs or rc not in (0,6):
            raise ValueError('contract')
        values.extend([33,33] if rc else [bucket(y),bucket(t)])
    return values


def variants(request):
    swaps={'reading':'entry','readings':'entries','running value':'accumulator',
           'secondary value':'second accumulator','zero-based index':'index beginning at zero',
           'state':'stored scalar','list length':'number of entries','magnitude':'absolute value',
           'Otherwise':'In all other cases','Initialize':'Set','Report':'Return',
           'plus':'added to','times':'multiplied by','exceeds':'is greater than'}
    pattern=r'\b('+'|'.join(sorted(swaps,key=len,reverse=True))+r')\b'
    def render(ex):
        return re.sub(pattern,lambda m:swaps[m.group()],ex)
    changed=render(request)
    # "plus" is commutative but "added to" reverses linguistic order and may
    # confuse the evaluation order of subexpressions. Keep the original order.
    changed=changed.replace('added to','plus')
    return [request,'Please calculate this. '+changed,
            'Use these rules for a signed integer list. '+request,
            'I am checking a spreadsheet before the end of the week. '+changed+
            ' The dates are just background.']


def exclusions(vm,rows):
    blocked=defaultdict(set)
    for t in rows:
        ids=identify(t['actions'])
        blocked['exact'].add(ids['exact'])
        blocked['family'].update([key(t['family'])] if t.get('cohort')=='D' else [])
        if t.get('cohort')=='C':
            blocked['flow'].add(ids['flow'])
        for q in t['words']:
            blocked['wording'].add(key(normalized(q)))
        code=lower(t['actions'])
        blocked['behavior'].add(key([vm(code,x,s)[:4] for x,s in CASES]))
    return blocked


def candidates(path,blocked):
    with gzip.open(path,'rt') as stream:
        for line in stream:
            r=json.loads(line)
            fp=r['fingerprints']
            if any(fp[k] in v for k,v in blocked.items()):
                continue
            if any(key(normalized(w)) in blocked['wording'] for w in variants(r['request'])):
                continue
            yield {k:r[k] for k in ('id','request','actions','family','fingerprints',
                                    'source','public','checks','labels')}


def split(rows,goals):
    """Counterbalance whole control topologies, matching strata without targets."""
    flow=lambda r:r['fingerprints']['flow']
    wanted=Counter(identify(t['actions'])['flow'] for t in goals if t['cohort'] in 'AB')
    availability=Counter(map(flow,rows))
    # Split within cohorts, greedily equalizing task counts and support.
    groups=[set(),set()]
    covered=[Counter(),Counter()]
    for f in sorted(wanted,key=lambda x:(-wanted[x],-availability[x],x)):
        if not availability[f]:
            continue
        by=Counter(t['cohort'] for t in goals if t['cohort'] in 'AB'
                   and identify(t['actions'])['flow']==f)
        dest=min(range(2),key=lambda j:(sum(covered[j][k]*v for k,v in by.items()),len(groups[j])))
        groups[dest].add(f)
        covered[dest].update(by)
    if not all(groups):
        raise RuntimeError('insufficient target flow support')
    # Each foreground example is paired with a different non-target topology
    # from the same algorithm family. Match length bucket first and operation
    # counts second. The other 3,488 examples are identical in both arms.
    buckets=defaultdict(list)
    targets=defaultdict(list)
    for r in rows:
        if flow(r) in wanted:
            targets[flow(r)].append(r)
        else:
            buckets[r['family']].append(r)
    used=set()
    paired=[[],[]]
    def counts_difference(a,b):
        diff=a.copy()
        diff.subtract(b)
        return diff
    def ops(r):
        return Counter(a[0] for a in r['actions'])
    for f in sorted(wanted):
        side=int(f in groups[1])
        added=0
        for r in targets[f]:
            eligible=buckets[r['family']]
            if not eligible:
                continue
            n=len(r['actions'])
            counts=ops(r)
            def gap(other):
                m=len(other['actions'])
                return (abs(n//16-m//16), sum(abs(k) for k in (counts_difference(counts,ops(other))).values()),abs(n-m))
            # Seeded candidate window to keep the match bounded.
            j=min(range(min(64,len(eligible))),key=lambda j:gap(eligible[j]))
            matched=eligible.pop(j)
            paired[side].append(r)
            paired[1-side].append(matched)
            used.add(matched['id'])
            added+=1
            if added==64:
                break
        if added!=64:
            raise ValueError(('insufficient matched flow',f,added))
    common=[r for r in rows if flow(r) not in wanted and r['id'] not in used]
    for part in paired:
        part.extend(common[:4000-len(part)])
        random.Random(22).shuffle(part)
    assert len(paired[0])==len(paired[1])==4000
    assert Counter(r['family'] for r in paired[0])==Counter(r['family'] for r in paired[1])
    rng=random.Random(22)
    # Hold structure fixed for quantity: each first-4k shape must have support
    # in the larger bank. Include at least one example per available topology.
    large=[]
    seen=set()
    for r in rows:
        if flow(r) not in seen:
            large.append(r)
            seen.add(flow(r))
    already={r['id'] for r in large}
    large.extend(t for t in rows if t['id'] not in already)
    large=large[:16000]
    assert len(large)==16000 and len(seen)<4000
    # Keep rare shapes in the first 4k, but avoid a fixed prefix curriculum.
    for k in (0,4000,8000,12000):
        part=large[k:k+4000]
        rng.shuffle(part)
        large[k:k+4000]=part
    frequent=Counter(flow(r) for r in large)
    narrow=sorted(large,key=lambda r:-frequent[flow(r)])[:4000]
    rng.shuffle(narrow)
    return dict(broad=large,narrow=narrow,left=paired[0],right=paired[1])


def profile(items):
    return dict(n=len(items),flow=len({r['fingerprints']['flow'] for r in items}),
                behavior=len({r['fingerprints']['behavior'] for r in items}),
                dependency=len({r['fingerprints']['dependency'] for r in items}),
                families=Counter(r['family'] for r in items),
                operations=Counter(a[0] for r in items for a in r['actions']),
                mean_rows=sum(len(r['actions']) for r in items)/len(items))


def project(r,vm):
    return dict(id=r['id'],words=r['words'] if 'words' in r else variants(r['request']),
                request=r['request'] if 'request' in r else r['words'][2],
                source=r['source'],actions=r['actions'],family=r['family'],
                spec=contract(vm,r['actions']),labels=r.get('labels',[-1]*len(r['actions'])))


def prepare(sealed,bank,out):
    out.mkdir()
    host=read(sealed/'private.json')
    guest=read(sealed/'guest.json')
    dev=read(sealed/'dev.json')
    with tempfile.TemporaryDirectory() as tmp:
        vm=engines(Path(tmp))[0]
        blocked=exclusions(vm,host+guest+dev)
        pool=list(candidates(bank,blocked))
        random.Random(2200).shuffle(pool)
        parts=split(pool,host)
        stats={k:profile(v) for k,v in parts.items()}
        stats['main']=profile(parts['broad'][:4000])
        by_id={r['id']:r for part in parts.values() for r in part}
        train=out/'train'
        train.mkdir()
        for name,part in parts.items():
            save(train/(name+'.json'),[r['id'] for r in part])
        save(train/'records.json',[project(r,vm) for r in by_id.values()])
        save(train/'dev.json',[dict(id=r['id'],request=r['words'][2]) for r in dev])
        save(out/'gpu-public.json',[dict(id=r['id'],words=r['words']) for r in host])
        save(out/'privileged.json',[project(r,vm) for r in host])
        exposures={name:set(r['fingerprints']['flow'] for r in subset[:4000])
                   for name,subset in parts.items()}
        matrix={r['id']:{k:identify(r['actions'])['flow'] in s for k,s in exposures.items()} for r in host}
        for c in ('A','B'):
            assert Counter((matrix[r['id']]['left'],matrix[r['id']]['right']) for r in host if r['cohort']==c)=={(True,False):8,(False,True):8}
        assert all(not any(matrix[r['id']].values()) for r in host if r['cohort']=='C')
        save(out/'exposure.json',matrix)
        reports={}
        for name,items in [('host',host),('dev',dev),('guest',guest),('fit',parts['broad'][:4000])]:
            reports[name]=survey(items,vm)
        save(out/'roundtrip.json',reports)
        print(stats['main'],flush=True)
        print('crossed',sum(t['left']!=t['right'] for t in matrix.values()))
        save(out/'design.json',dict(cells=stats,pool=len(pool),
            blocked={k:len(v) for k,v in blocked.items()}))


if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:]))
