"""Boat-only verified experience factory. No sealed labels enter generation."""
from collections import Counter,defaultdict
import gzip
import hashlib
import itertools
import json
import multiprocessing as mp
from pathlib import Path
import random
import sys
import tempfile
import time

from reflex.graph import lower,inspect_graph
from ..native_modality_v19.bench import canonical
from ..native_modality_v19.live import number
from ..native_modality_v19.judge import read,save
from ..native_modality_v19.record import engines,coverage,transitions
from ..native_modality_v20.corpus import topology
from ..native_modality_v20.text_judge import body,run

MAX=2**31-1
MIN=-2**31
CASES=[([2,-3,4,0],5),([],-2),([3,6,0,-1],1),([-1,1,0,-1],-1),
       ([2,2,-2,4],2),([1,-2,-5,6,3],0),([0],0),([1],1),([-1],0),
       ([MAX,1,-1],3),([MIN,-1],MIN),([0,MAX,MIN],MAX),([-3,2,7,-1,2],7),
       ([4,3,2,1],-1),([0,0,0,0],2),([5,-4,3,-2,1],-5)]
SCHEMA='xs:i32[0..64], state:i32 -> checked result:i32, state:i32, unchanged xs'


def key(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def normalized(q):
    return ' '.join(q.lower().split())


def identify(actions):
    return dict(exact=key(number(actions)[0]),dependency=key(canonical(actions)),
                coarse=key(canonical(actions,True)),flow=key(topology(actions)))


def exclusion(sealed,out):
    # Steward only. Release hash sets, never witness inputs or outputs.
    rows=read(sealed/'private.json')+read(sealed/'guest.json')
    rows += [r['setup'] for r in rows if r.get('setup')]
    sets=defaultdict(set)
    with tempfile.TemporaryDirectory() as folder:
        vm,_,_=engines(Path(folder))
        for r in rows:
            ids=identify(r['actions'])
            sets['exact'].add(ids['exact'])
            c=r.get('cohort','guest')
            if c!='A':
                sets['dependency'].add(ids['dependency'])
            if c=='C':
                sets['flow'].add(ids['flow'])
            if c=='D':
                sets['family'].add(key(r['family']))
            for k in ['request','paraphrase']:
                if r.get(k):
                    sets['wording'].add(key(normalized(r[k])))
            code=lower(r['actions'])
            sets['behavior'].add(key([vm(code,x,s)[:4] for x,s in CASES]))
    save(out,{k:sorted(v) for k,v in sets.items()})


def init(folder,blocked):
    global vm,traced,tape,exclude
    import os
    scratch=Path(folder)/str(os.getpid())
    scratch.mkdir()
    vm,traced,tape=engines(scratch)
    exclude=blocked


def verify(entry):
    idx,t=entry
    actions=t['actions']
    if not 1<=len(actions)<=96:
        return 'capacity'
    ids=identify(actions)
    ids.update(family=key(t['family']),wording=key(normalized(t['request'])))
    for k,h in ids.items():
        if h in exclude.get(k,()):
            return 'excluded_'+k
    source=body(t['source'])
    info=inspect_graph(actions)
    assert not info['errors'] and len(info['reachable'])==len(info['blocks']), (idx,info['errors'])
    code=info['rows']
    outcomes=[]
    steps=0
    for xs,s in CASES:
        expected=run(source,xs,s)
        got=vm(code,xs,s)
        assert got[:4]==expected and got[3]==xs and got[0] in (0,6),(idx,xs,s,got,expected,t)
        steps+=got[4]
        outcomes.append(got[:4])
    ids['behavior']=key(outcomes)
    if ids['behavior'] in exclude.get('behavior',()):
        return 'excluded_behavior'
    # Real trace for one ordinary and one boundary invocation, preserve branch,
    # carried values, writes and termination on first and last visits.
    scope=coverage(actions,code)
    labels=[-1]*len(actions)
    log=[]
    for j in (0,9):
        xs,s=CASES[j]
        got=traced(code,xs,s)
        assert got==vm(code,xs,s)
        counts=Counter()
        snapshots={}
        for e in transitions(tape,got,code,scope):
            bits=(int(e['state'][0]!=e['state'][1])|2*bool(e['writes'])|4*bool(e['zero'])|
                  8*e['terminated']|16*bool(e['fault']))
            a,b=e['span']
            for k in range(a,b+1):
                labels[k]=max(0,labels[k])|bits
            counts[a]+=1
            snap=[e['pc'],e['state'],e['edge'],e['inputs'][:10],e['zero'],e['fault']]
            snapshots.setdefault(a,[snap,None])[1]=snap
        log.append(dict(case=j,visits=sorted(counts.items()),snapshots=sorted(snapshots.items())))
    cases=[[xs,s,None if rc else y,state] for (xs,s),(rc,y,state,_) in zip(CASES,outcomes)]
    return dict(t,id=f't{idx:07}',public=cases[:6],checks=cases[6:],schema=SCHEMA,
                labels=labels,trace=log,ports=info['compatible'],fingerprints=ids,
                steps=steps,lowered=len(code))


def stats(rows):
    count=len(rows)
    ids=[r['fingerprints'] for r in rows]
    cardinalities={k:len({s[k] for s in ids}) for k in ('exact','dependency','coarse','flow','behavior')}
    return dict(count=count,distinct=cardinalities,near_duplicate_fraction=1-cardinalities['coarse']/count,
        families=Counter(r['family'] for r in rows),depth=Counter(r['depth'] for r in rows),
        passes=Counter(r['passes'] for r in rows),operations=Counter(a[0] for r in rows for a in r['actions']),
        stateful=sum(any(a[0]==4 for a in r['actions']) for r in rows),
        calls=sum(any(a[0]==12 for a in r['actions']) for r in rows),
        branch_count=Counter(sum(a[0]==15 for a in r['actions']) for r in rows),
        rows_mean=sum(len(r['actions']) for r in rows)/count,
        rows_max=max(len(r['actions']) for r in rows),lowered_max=max(r['lowered'] for r in rows),
        executions=len(CASES)*count,steps=sum(r['steps'] for r in rows))


def generate(blocked,folder,size,jobs):
    from .generate import stream
    folder.mkdir()
    start=time.monotonic()
    skip=Counter()
    seen=defaultdict(set)
    used=0
    milestones={}
    cases=enumerate(stream(seed=21))
    with tempfile.TemporaryDirectory() as tmp, mp.Pool(jobs,init,(tmp,{k:set(v) for k,v in read(blocked).items()})) as pool, \
         gzip.open(folder/'experience.jsonl.gz','wt',compresslevel=3) as f:
        # Feed bounded chunks. Never preconsume an infinite generator.
        while used<size:
            block=list(itertools.islice(cases,min(1024,max(32,size-used))))
            if not block:
                raise RuntimeError('stream exhausted')
            for r in pool.imap(verify,block,chunksize=16):
                if isinstance(r,str):
                    skip[r]+=1
                    continue
                fp=r['fingerprints']
                collision=next((k for k in ('exact','wording') if fp[k] in seen[k]),None)
                if collision:
                    skip['duplicate_'+collision]+=1
                    continue
                for k,h in fp.items():
                    seen[k].add(h)
                f.write(json.dumps(r,separators=(',',':'))+'\n')
                used+=1
                if used in (100,1000,10000,100000,size):
                    milestones[used]={k:len(v) for k,v in seen.items()}
                    print(used,milestones[used],skip,round(time.monotonic()-start,2),flush=True)
                if used==size:
                    break
            if sum(skip.values())>size*20:
                raise RuntimeError('deduplication limit')
    save(folder/'growth.json',dict(milestones=milestones,skipped=skip,elapsed=time.monotonic()-start,
        size=size,workers=jobs,inputs=CASES))

def cells(folder,count):
    # Hold out behavior fingerprints. Sample each cell with identical quotas by
    # family and approximate length. Layout transformations are never new tasks.
    rng=random.Random(2101)
    pool=[]
    with gzip.open(folder/'experience.jsonl.gz','rt') as f:
        for line in itertools.islice(f,20000):
            r=json.loads(line)
            for k in ('ports','trace'):
                r.pop(k)
            pool.append(r)
    rng.shuffle(pool)
    dev=[]
    held=set()
    for r in pool:
        b=r['fingerprints']['behavior']
        if b not in held:
            dev.append(r)
            held.add(b)
            if len(dev)==256:
                break
    rows=[r for r in pool if r['fingerprints']['behavior'] not in held]
    assert len(rows)>=count and len(dev)==256
    groups=defaultdict(list)
    for r in rows:
        groups[r['family'],len(r['actions'])//16].append(r)
    def spread(group,high):
        buckets=defaultdict(list)
        for r in group:
            buckets[r['fingerprints']['flow']].append(r)
        bins=sorted(buckets.values(),key=len,reverse=True)
        if high:
            for items in itertools.zip_longest(*bins):
                yield from (x for x in items if x is not None)
        else:
            yield from itertools.chain.from_iterable(bins)
    order=[(r['family'],len(r['actions'])//16) for r in rows[:count]]
    result={'development':stats(dev)}
    save(folder/'dev.json',dev)
    for high in [False,True]:
        queues={k:iter(spread(group,high)) for k,group in groups.items()}
        ordered=[next(queues[k]) for k in order]
        label='wide' if high else 'narrow'
        for n in (min(1000,count//2),count):
            result[f'{label}{n}']=stats(ordered[:n])
        save(folder/(label+'.json'),ordered)
    save(folder/'design.json',result)
    print([(k,r['distinct']) for k,r in result.items()])


if __name__=='__main__':
    assert __debug__
    mode,*args=sys.argv[1:]
    if mode=='exclude':
        exclusion(*map(Path,args))
    elif mode=='make':
        generate(Path(args[0]),Path(args[1]),int(args[2]),int(args[3]))
    elif mode=='split':
        cells(Path(args[0]),int(args[1]))
    else:
        raise ValueError(mode)
