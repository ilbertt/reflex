"""Boat. Disconnected paired attempts, then a separate offline verification pass."""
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
    result = {k:item[k] for k in ('id','request','public','probes')}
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
                bank_max=1024,limit=512,probes=9,disagreement=2,fuel=4096,
                source={p.name:digest(p) for p in Path(__file__).parent.iterdir()
                        if p.suffix in ('.inc','.py','.sh')})


EXTRA = [([-1],-1),([1,1,1],1),([2147483647,1,-1],3),([0,-3,2,2],2),
         ([3,-2,4,5],-2),([-2147483648,0],0)]


def attempt(t,item,change,neural):
    old = graph(t)
    before,sched = state(t)
    assert [(xs,s) for xs,s,*_ in item['public']]==[([2,-3,4,0],5),([],-2),([3,6,0,-1],1)]
    assert [(xs,s) for xs,s,*_ in item['probes']]==EXTRA
    args = [0,0,int(change),int(neural)]
    for _,_,y,st in item['public']:
        assert y is not None
        args.extend([y,st])
    for _,_,y,st in item['probes']:
        args.extend([6,0,st] if y is None else [0,y,st])
    command='/learn21 '+num(args)+' '+item['request']
    assert len(command)<=1024 and command.isascii()
    raw,status=keys(t,command,None)
    assert graph(t)==old and state(t)[0]==before
    assert not any(select(raw,k) for k in ('NATIVE17','NATIVE18','NATIVE19','NATIVE20','DRAFT16','ACTIVE16'))
    obs=one(raw,'NATIVE21')
    assert obs[:3]==[int(change),int(neural),sched[3]+int(neural)]
    total,valid,queries,winner,blocked,disagree,initial,survivors,accepted=obs[3:]
    assert bool(blocked)==bool(change and not old['actions'])
    trials=select(raw,'TRIAL21')
    assert len(trials)==total<=512 and (not trials)==bool(blocked)
    if neural and trials:
        assert trials[0][1]==-1
    expected_calls=0
    hits=[]
    for j,r in enumerate(trials):
        assert len(r)==15 and r[0]==j and -1<=r[4]<=9
        if r[4]<0:
            continue
        observed=sum(r[5+3*k:8+3*k]==[0,*pair[2:]] for k,pair in enumerate(item['public']))
        assert observed==min(3,r[4])
        expected_calls+=3
        if observed==3:
            expected_calls+=r[4]-3+int(r[4]<9)
        if r[4]==9:
            hits.append(j)
            expected_calls+=2
    assert expected_calls==queries and valid==sum(r[4]>=0 for r in trials)
    assert initial==sum(r[4]>=3 for r in trials)
    assert winner==(hits[0] if hits else -1) and len(hits)==survivors
    assert bool(accepted)==bool(hits and not disagree)
    actions,rows=select(raw,'ACTION19'),select(raw,'ROW19')
    splice=select(raw,'SPLICE21')
    admission=None
    if accepted:
        assert status==0 and actions and rows
        if change:
            lo,deleted,inserted=one(raw,'SPLICE21')
            assert actions!=old['actions'] and deleted+inserted
            assert old['actions'][:lo]+actions[lo:lo+inserted]+old['actions'][lo+deleted:]==actions
        scope=one(raw,'SCOPE21')
        assert scope[:3]==[0,0,old['info'][2]+1]
        confirm='/admit '+str(item['public'][0][2])+' '
        _,bad=keys(t,confirm+num([1,*scope[1:]]),None)
        assert bad!=0 and graph(t)==old and state(t)[0]==before
        reply,admission=keys(t,confirm+num(scope),None)
        assert bool(select(reply,'ACTIVE16'))==(admission==0)
    else:
        assert status!=0 and not (actions or rows or splice)
    after=graph(t)
    if admission==0:
        assert after['actions']==actions and after['rows']==rows
        assert after['info'][2]==old['info'][2]+1
    else:
        assert after==old and state(t)[0]==before
    return dict(id=item['id'],request=item['request'],change=change,neural=neural,
                trials=trials,observations=obs,direct=select(raw,'DIRECT21'),actions=actions,
                rows=rows,splice=splice,status=status,admission=admission,before=old,after=after,
                job=state(t)[0],initial_state=before[5],winner=winner,
                inference_ms=one(raw,'INFER21')[0]/t.cycles_per_ms,
                search_ms=one(raw,'SEARCH21')[0]/t.cycles_per_ms)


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


def score(a,goal,run,guest):
    from reflex.graph import lower
    assert goal['id']==a['id']
    a.update(correct=False,hidden=[0,len(goal['hidden'])],passed_hidden=False,
             structural=False,fresh=False,direct_correct=False,origin='abstain')
    def exact(code,case):
        xs,s,y,st=case
        want=(6,0,s,xs) if y is None else (0,y,st,xs)
        got=run(code,xs,s)
        return got[:4]==want and got[4]<=4096
    if a['direct'] and not a['observations'][7]:
        code=guest(a['direct'])
        a['direct_valid']=code is not None
        a['direct_correct']=bool(code and all(exact(code,c) for c in
                                  goal['public']+goal['probes']+goal['hidden']))
    if not a['actions']:
        return
    winner=a['trials'][a['winner']]
    a['origin']='direct' if winner[1]==-1 else 'memory' if winner[2]<0 else 'edited'
    assert guest(a['actions'])==a['rows']
    host=lower(a['actions'])
    assert all(exact(a['rows'],case) for case in goal['public']+goal['probes'])
    for case in goal['hidden']:
        xs,s,y,ns=case
        got=run(a['rows'],xs,s)
        assert run(host,xs,s)[:4]==got[:4]
        if exact(a['rows'],case):
            a['hidden'][0]+=1
        elif 'failure' not in a:
            a['failure']=dict(input=[xs,s],expected=[y,ns],observed=got)
    a['passed_hidden']=a['hidden'][0]==a['hidden'][1]
    xs,s=a['input'][:],a['initial_state']
    fresh=True
    reference=lower(goal['actions'])
    for field,extra in [('job',[]),('append',[-6]),('post_boot',[9])]:
        xs.extend(extra)
        rc,answer,s,after,_=run(reference,xs,s)
        fresh &= rc==0 and after==xs and a[field][5:8]==[s,answer,0]
    a['fresh']=fresh
    a['correct']=a['admission']==0 and a['passed_hidden'] and fresh
    if a['change']:
        lo,old,new=a['splice'][0]
        a['structural']=max(sum(row[0]==23 for row in rows[lo:lo+n])
                            for rows,n in ((a['before']['actions'],old),(a['actions'],new)))>=2


def main(elf,weights,panel,out):
    if not __debug__:
        raise SystemExit('enable assertions')
    out.mkdir(parents=True,exist_ok=False)
    seal = frozen(elf,weights,panel)
    write(out/'seal.json',seal)
    tasks = [public(r) for r in json.loads(panel.read_text())]
    assert len(tasks)==8 and ['setup' in r for r in tasks]==[False]*6+[True]*2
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
    from ...native_modality_v19.guest.test_lower import compile_subset
    hidden = json.loads(panel.read_text())
    summary = {}
    with tempfile.TemporaryDirectory() as work:
        run = engines(Path(work))[0]
        guest = compile_subset(Path(work))
        for mode,groups in results.items():
            for stages,item in zip(groups,hidden,strict=True):
                if len(stages)==2:
                    score(stages[0],item['setup'],run,guest)
                score(stages[-1],item,run,guest)
                stages[-1]['accepted'] = all(a['correct'] for a in stages)
            panel_rows = [g[-1] for g in groups]
            summary[mode] = dict(successes=sum(a['accepted'] for a in panel_rows),
                wrong_installs=sum(a['admission']==0 and not a['correct'] for a in panel_rows),
                wrong_setup_installs=sum(g[0]['admission']==0 and not g[0]['correct']
                                         for g in groups if len(g)==2),
                structural_changes=sum(a['accepted'] and a['structural'] for a in panel_rows),
                total_trials=sum(len(a['trials']) for a in panel_rows),
                direct_correct=sum(a['direct_correct'] for a in panel_rows),
                queries=sum(a['observations'][5] for a in panel_rows),
                tasks=[dict(id=a['id'],origin=a['origin'],direct_correct=a['direct_correct'],accepted=a['accepted'],hidden=a['hidden'],
                            trials=len(a['trials']),admission=a['admission'],
                            structural=a['structural'],fresh=a['fresh'],
                            blocked=bool(a['observations'][7]),ambiguous=bool(a['observations'][8])) for a in panel_rows])
    write(out/'scored.json',results)
    write(out/'summary.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
