"""Boat. One numerical proposal, no repair. Score only after all cold boots."""
import json
import mmap
from pathlib import Path
import sys
import tempfile

from ...native_modality_v9.boot_assets import region,digest
from ...native_modality_v14.study.guest import ok,one,select
from ...native_modality_v16.storage.crash import kill
from ...native_modality_v16.storage.disk import create
from ...native_modality_v17.guest.demo import keys,num,state
from ...native_modality_v19.guest.demo import graph,boot,append,persist
from ...native_modality_v21.guest.live import EXTRA,write,public
from .corpus import PANEL,execute,tasks


def frozen(elf,weights):
    blob=weights.read_bytes()
    start,n=region(elf)
    with elf.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
        pos=data.find(blob,start,start+n)
        assert pos>=start and data.find(blob,pos+1,start+n)<0
    return dict(elf=digest(elf),student=digest(weights),panel=digest(PANEL),proposals=1,
                limit=12,probes=9,fuel=4096,retrieval=False,repair=False,
                source={p.name:digest(p) for p in Path(__file__).parent.iterdir()
                        if p.suffix in ('.inc','.py','.sh')})


def attempt(t,item,change):
    old=graph(t)
    before,sched=state(t)
    assert not sched[3] and (change or not old['actions'])
    assert [(xs,s) for xs,s,*_ in item['public']]==[([2,-3,4,0],5),([],-2),([3,6,0,-1],1)]
    assert [(xs,s) for xs,s,*_ in item['probes']]==EXTRA
    args=[0,0,int(change)]
    for _,_,y,st in item['public']:
        assert y is not None
        args.extend([y,st])
    for _,_,y,st in item['probes']:
        args.extend([6,0,st] if y is None else [0,y,st])
    command='/stack23 '+num(args)+' '+item['request']
    assert len(command)<=1024 and command.isascii()
    raw,status=keys(t,command,None)
    assert graph(t)==old and state(t)[0]==before
    assert not any(select(raw,k) for k in ('NATIVE17','NATIVE18','NATIVE19','NATIVE20',
                                           'NATIVE21','NATIVE22','DRAFT16','ACTIVE16','TRIAL21'))
    obs=one(raw,'NATIVE23')
    forwards,rc,n,valid,hits,accepted,blocked=obs
    tape=[v for v, in select(raw,'TOKEN23')]
    proposal=select(raw,'DIRECT23')
    probes=select(raw,'PROBE23')
    assert forwards==1 and rc in range(4) and len(proposal)==n<=96 and len(tape)<=12
    assert blocked==bool(change and not old['actions'])
    assert len(probes)==9*valid and not (rc and valid)
    assert [p[0] for p in probes]==list(range(len(probes)))
    checks=item['public']+item['probes']
    assert hits==sum(p[1:]==([6,0,s] if y is None else [0,y,st])
                     for p,(_,s,y,st) in zip(probes,checks))
    assert accepted==(hits==9 and not blocked and proposal!=old['actions'])
    actions,rows=select(raw,'ACTION19'),select(raw,'ROW19')
    splice=select(raw,'SPLICE23')
    admission=None
    if accepted:
        assert status==0 and actions==proposal and rows
        if change:
            (lo,old_n,new_n),=splice
            assert old['actions'][:lo]+actions[lo:lo+new_n]+old['actions'][lo+old_n:]==actions
        scope=one(raw,'SCOPE21')
        assert scope[:3]==[0,0,old['info'][2]+1]
        confirm='/admit '+str(item['public'][0][2])+' '
        _,bad=keys(t,confirm+num([1,*scope[1:]]),None)
        assert bad!=0 and graph(t)==old and state(t)[0]==before
        reply,admission=keys(t,confirm+num(scope),None)
        assert bool(select(reply,'ACTIVE16'))==(admission==0)
    else:
        assert status!=0 and not (actions or rows or splice or select(raw,'SCOPE21'))
    after=graph(t)
    if admission==0:
        assert after['actions']==actions and after['rows']==rows and after['info'][2]==old['info'][2]+1
    else:
        assert after==old and state(t)[0]==before
    return dict(id=item['id'],request=item['request'],observations=obs,direct=proposal,probes=probes,
                actions=actions,rows=rows,status=status,admission=admission,after=after,
                tape=tape,before=old,change=change,splice=splice,
                job=state(t)[0],initial_state=before[5],
                inference_ms=one(raw,'INFER23')[0]/t.cycles_per_ms,
                verify_ms=one(raw,'VERIFY23')[0]/t.cycles_per_ms)


def dialogue(elf, dest, item):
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
            a = attempt(t,stage,bool(i))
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
            if i and a["admission"]==0:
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
    a.update(correct=False,hidden=[0,len(goal['hidden'])],fresh=False,direct_correct=False,
             exact=a['tape']==goal['tape'] and not a['observations'][1])
    code=None if a['observations'][1] else guest(a['direct'])
    assert (code is not None)==a['observations'][3]
    if code is None:
        return
    host=lower(a['direct'])
    for xs,s,y,st in goal['hidden']:
        got=run(code,xs,s)
        assert run(host,xs,s)[:4]==got[:4]
        v,state_out=execute(a['tape'],xs,s)
        assert got[:4]==((6,0,s,xs) if v is None else (0,v,state_out,xs))
        want=(6,0,s,xs) if y is None else (0,y,st,xs)
        if got[:4]==want and got[4]<=4096:
            a['hidden'][0]+=1
        elif 'failure' not in a:
            a['failure']=dict(input=[xs,s],expected=[y,st],observed=got)
    a['direct_correct']=a['hidden'][0]==a['hidden'][1] and a['observations'][4]==9
    if a['admission']!=0:
        return
    assert code==a['rows']
    xs,s=a['input'][:],a['initial_state']
    fresh=True
    for field,extra in [('job',[]),('append',[-6]),('post_boot',[9])]:
        xs.extend(extra)
        answer,s=execute(goal['tape'],xs,s)
        fresh &= answer is not None and a[field][5:8]==[s,answer,0]
    a['fresh']=fresh
    a['correct']=fresh and a['direct_correct']


def main(elf,weights,out):
    if not __debug__:
        raise SystemExit('enable assertions')
    out.mkdir(parents=True,exist_ok=False)
    seal=frozen(elf,weights)
    write(out/'seal.json',seal)
    goals=list(tasks())
    assert [r['id'] for r in goals]==[f'G{i}' for i in range(8)]+['setup']
    attempts=[]
    for i,goal in enumerate(goals[:-1]):
        print('direct',i,flush=True)
        item=public(goal)
        if i>=4:
            item['setup']=public(goals[-1])
        attempts.append(dialogue(elf,out/str(i),item))
        write(out/'attempts.json',attempts)
    from ...native_modality_v17.corpus.build import engines
    from ...native_modality_v19.guest.test_lower import compile_subset
    assert frozen(elf,weights)==seal
    with tempfile.TemporaryDirectory() as work:
        vm=engines(Path(work))[0]
        guest=compile_subset(Path(work))
        for stages,goal in zip(attempts,goals[:-1],strict=True):
            if len(stages)==2:
                score(stages[0],goals[-1],vm,guest)
            score(stages[-1],goal,vm,guest)
            stages[-1]['success']=all(a['correct'] for a in stages)
    final=[s[-1] for s in attempts]
    all_attempts=[a for s in attempts for a in s]
    summary=dict(successes=sum(a['success'] for a in final),
                 setup_successes=sum(a['correct'] for a in all_attempts if a['id']=='setup'),
                 wrong_installs=sum(a['admission']==0 and not a['correct'] for a in all_attempts),
                 abstentions=sum(a['admission'] is None for a in final),
                 direct_correct=sum(a['direct_correct'] for a in final),
                 valid=sum(a['observations'][3] for a in final),proposals=len(all_attempts),
                 queries=sum(len(a['probes']) for a in all_attempts),
                 tasks=[{k:a[k] for k in ('id','observations','direct_correct','correct','hidden',
                                          'fresh','admission','restored_forwards','success','exact',
                                          'tape','change')} for a in final])
    write(out/'scored.json',attempts)
    write(out/'summary.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
