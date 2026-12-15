"""Boat. Disconnected paired attempts, then a separate offline verification pass."""
import hashlib
import json
import mmap
from pathlib import Path
import sys
import tempfile

from ...native_modality_v9.boot_assets import region, digest
from ...native_modality_v14.study.guest import ok, one, select
from ...native_modality_v16.storage.crash import kill
from ...native_modality_v16.storage.disk import create
from ...native_modality_v17.guest.demo import keys, num, state
from ...native_modality_v19.guest.demo import graph, boot, append, persist


def write(path, value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')


def public(item):
    result = {k:item[k] for k in ('id','request','public')}
    if 'setup' in item:
        result['setup'] = public(item['setup'])
    return result


def frozen(elf, weights, panel):
    # Confirm the complete adapter occurs once in the actual resident section.
    blob = weights.read_bytes()
    start, n = region(elf)
    with elf.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
        pos = data.find(blob,start,start+n)
        assert pos>=start and data.find(blob,pos+1,start+n)<0
    manifest = json.loads(panel.with_name('manifest.json').read_text())
    assert digest(panel)==manifest['sha256'][panel.name]
    return dict(elf=digest(elf),student=digest(weights),panel=digest(panel),
                space=21600,limit=512,probes=3,fuel=4096,
                source={p.name:digest(p) for p in Path(__file__).parent.iterdir()
                        if p.suffix in ('.inc','.py','.sh')})


def attempt(t, item, change, neural):
    old = graph(t)
    before, sched = state(t)
    pairs = item['public']
    assert [(p[0],p[1]) for p in pairs]==[([2,-3,4,0],5),([],-2),([3,6,0,-1],1)]
    args = [0,0,int(change),int(neural)] + [z for p in pairs for z in p[2:]]
    raw, status = keys(t,'/seek20 '+num(args)+' '+item['request'],None)
    assert graph(t)==old and state(t)[0]==before
    assert not any(select(raw,k) for k in ('NATIVE17','NATIVE18','NATIVE19','DRAFT16','ACTIVE16'))
    obs = one(raw,'NATIVE20')
    assert obs[:5]==[int(change),int(neural),sched[3]+int(neural),21600,512]
    queries, invalid, matched, blocked = obs[5:]
    assert bool(blocked)==bool(change and not old['actions'])
    trials = select(raw,'TRIAL20')
    assert len({r[0] for r in trials})==len(trials)<=512
    assert queries==3*(len(trials)-invalid)
    assert invalid==sum(r[1]<0 for r in trials)
    for i,r in enumerate(trials):
        assert len(r)==11 and 0<=r[0]<21600
        if r[1]<0:
            continue
        hits = sum(r[2+k*3:5+k*3]==[0,*pair[2:]] for k,pair in enumerate(pairs))
        assert hits==r[1] and (hits==3)==(r[0]==matched and i==len(trials)-1)
    actions, rows = select(raw,'ACTION19'),select(raw,'ROW19')
    vec = select(raw,'VECTOR20')
    splice = select(raw,'SPLICE20')
    admission = None
    if matched>=0:
        assert trials[-1][:2]==[matched,3] and status==0 and len(vec)==1
        assert actions and rows
        if change:
            lo,deleted,inserted = one(raw,'SPLICE20')
            assert actions!=old['actions'] and deleted+inserted
            assert old['actions'][:lo]+actions[lo:lo+inserted]+old['actions'][lo+deleted:]==actions
        reply, admission = keys(t,'/admit '+str(pairs[0][2]),None)
        assert bool(select(reply,'ACTIVE16'))==(admission==0)
    else:
        assert status!=0 and (blocked or len(trials)==512) and not (actions or rows or vec or splice)
    after = graph(t)
    if admission==0:
        assert after['actions']==actions and after['rows']==rows
        assert after['info'][2]==old['info'][2]+1
    else:
        assert after==old and state(t)[0]==before
    return dict(id=item['id'],request=item['request'],change=change,neural=neural,
                trials=trials,observations=obs,vector=vec[0] if vec else None,
                actions=actions,rows=rows,splice=splice,status=status,admission=admission,
                before=old,after=after,job=state(t)[0],initial_state=before[5],
                inference_ms=one(raw,'INFER20')[0]/t.cycles_per_ms,
                search_ms=one(raw,'SEARCH20')[0]/t.cycles_per_ms)


def dialogue(elf, dest, item, neural):
    dest.mkdir(parents=True,exist_ok=False)
    disk = create(dest/'disk.raw')
    records = [[6,13,1],[-2,14,0],[4,15,1],[0,16,0],[3,17,0]]
    replies = []
    for i, stage in enumerate(([item['setup']] if 'setup' in item else [])+[item]):
        with boot(elf,disk,dest,'request'+str(i)) as t:
            if not i:
                assert not graph(t)['actions'] and not state(t)[0][1]
                ok(t,'/pause')
                keys(t,'/table 0 1 1 4')
                for row in records:
                    keys(t,'/row 0 '+num(row))
            else:
                assert state(t)[1][3]==0 and graph(t)==replies[-1]['after']
            assert select(ok(t,'/export 0'),'ENTRY')==records
            t.shot(dest/f'{i}-start.ppm')
            a = attempt(t,stage,bool(i),neural)
            a['input'] = [r[0] for r in records]
            t.shot(dest/f'{i}-draft.ppm')
            records.append([-6,18+i,1])
            a['append'] = append(t,records[-1])
            assert graph(t)==a['after']
            persist(t,2*i+1)
            kill(t)
        with boot(elf,disk,dest,'restart'+str(i)) as t:
            assert one(ok(t,'/disk'),'DISK16')[:3]==[1,2*i+1,0]
            assert select(ok(t,'/export 0'),'ENTRY')==records
            assert graph(t)==a['after'] and state(t)[0]==a['append']
            if i:
                ok(t,'/previous')
                assert graph(t)==a['before']
                ok(t,'/recover')
                assert graph(t)==a['after']
            records.append([9,23+i,1])
            a['post_boot'] = append(t,records[-1])
            a['restored_forwards'] = state(t)[1][3]
            assert a['restored_forwards']==0 and graph(t)==a['after']
            t.shot(dest/f'{i}-restored.ppm')
            persist(t,2*i+2)
            kill(t)
        replies.append(a)
        write(dest/'decisions.json',replies)
    return replies


def score(a, goal, run):
    from reflex.graph import lower
    from reflex.regions import build, ARITIES
    from ..oracle import oracle
    assert goal['id']==a['id']
    a.update(correct=False, hidden=[0,len(goal['hidden'])], passed_hidden=False,
             structural=False, fresh=False)
    if not a['actions']:
        return
    assert build(a['vector'])==a['actions']
    key = 0
    for x,n in zip(a['vector'],ARITIES,strict=True):
        key = key*n + x
    assert key==a['observations'][7]
    host = lower(a['actions'])
    for xs,s,y,ns in goal['hidden']:
        got = run(a['rows'],xs,s)
        assert run(host,xs,s)[:4]==got[:4]
        want = (6,0,s,xs) if y is None else (0,y,ns,xs)
        if got[:4]==want and got[4]<=4096:
            a['hidden'][0]+=1
        elif 'failure' not in a:
            a['failure'] = dict(input=[xs,s],expected=want,observed=got)
    a['passed_hidden'] = a['hidden'][0]==a['hidden'][1]
    xs,s = a['input'][:],a['initial_state']
    fresh = True
    for field,extra in [('job',[]),('append',[-6]),('post_boot',[9])]:
        xs.extend(extra)
        answer,s = oracle(goal['v'],xs,s)
        fresh &= answer is not None and a[field][5:8]==[s,answer,0]
    a['fresh'] = fresh
    a['correct'] = a['admission']==0 and a['passed_hidden'] and fresh
    if a['change']:
        lo,old,new = a['splice'][0]
        a['structural'] = max(sum(row[0]==23 for row in rows[lo:lo+n])
                              for rows,n in ((a['before']['actions'],old),(a['actions'],new)))>=2


def main(elf,weights,panel,out):
    if not __debug__:
        raise SystemExit('enable assertions')
    out.mkdir(parents=True,exist_ok=False)
    seal = frozen(elf,weights,panel)
    write(out/'seal.json',seal)
    tasks = [public(r) for r in json.loads(panel.read_text())]
    assert len(tasks)==6 and ['setup' in r for r in tasks]==[False]*4+[True]*2
    results = {}
    for mode in ('neural','unguided'):
        results[mode]=[]
        for index,item in enumerate(tasks):
            print(mode,index,flush=True)
            steps = dialogue(elf,out/mode/str(index),item,mode=='neural')
            results[mode].append(steps)
            write(out/'attempts.json',results)
    # No verifier or hidden feedback in the guest loop. Both arms are now closed.
    from ...native_modality_v17.corpus.build import engines
    assert frozen(elf,weights,panel)==seal
    hidden = json.loads(panel.read_text())
    summary = {}
    with tempfile.TemporaryDirectory() as work:
        run = engines(Path(work))[0]
        for mode,groups in results.items():
            for stages,item in zip(groups,hidden,strict=True):
                if len(stages)==2:
                    score(stages[0],item['setup'],run)
                score(stages[-1],item,run)
                stages[-1]['accepted'] = all(a['correct'] for a in stages)
            panel_rows = [g[-1] for g in groups]
            summary[mode] = dict(successes=sum(a['accepted'] for a in panel_rows),
                wrong_installs=sum(a['admission']==0 and not a['correct'] for a in panel_rows),
                wrong_setup_installs=sum(g[0]['admission']==0 and not g[0]['correct']
                                         for g in groups if len(g)==2),
                structural_changes=sum(a['accepted'] and a['structural'] for a in panel_rows),
                total_trials=sum(len(a['trials']) for a in panel_rows),
                queries=sum(a['observations'][5] for a in panel_rows),
                tasks=[dict(id=a['id'],accepted=a['accepted'],hidden=a['hidden'],
                            trials=len(a['trials']),admission=a['admission'],
                            structural=a['structural'],fresh=a['fresh'],
                            blocked=bool(a['observations'][8])) for a in panel_rows])
    write(out/'scored.json',results)
    write(out/'summary.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
