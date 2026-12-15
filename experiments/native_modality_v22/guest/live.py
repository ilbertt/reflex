"""Boat. Eight single-attempt direct dialogues, then offline adjudication."""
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
from ...native_modality_v21.guest.live import EXTRA,write


def frozen(elf,weights,panel):
    blob=weights.read_bytes()
    start,n=region(elf)
    with elf.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
        pos=data.find(blob,start,start+n)
        assert pos>=start and data.find(blob,pos+1,start+n)<0
    manifest=json.loads(panel.with_name('manifest.json').read_text())
    assert digest(panel)==manifest['sha256'][panel.name]
    return dict(elf=digest(elf),student=digest(weights),panel=digest(panel),proposals=1,
                limit=96,probes=9,fuel=4096,retrieval=False,repair=False,
                source={p.name:digest(p) for p in Path(__file__).parent.iterdir()
                        if p.suffix in ('.inc','.py','.sh')})


def attempt(t,item):
    old=graph(t)
    before,sched=state(t)
    assert not old['actions'] and not before[1] and not sched[3]
    assert [(xs,s) for xs,s,*_ in item['public']]==[([2,-3,4,0],5),([],-2),([3,6,0,-1],1)]
    assert [(xs,s) for xs,s,*_ in item['probes']]==EXTRA
    args=[0,0]
    for _,_,y,st in item['public']:
        assert y is not None
        args.extend([y,st])
    for _,_,y,st in item['probes']:
        args.extend([6,0,st] if y is None else [0,y,st])
    command='/direct22 '+num(args)+' '+item['request']
    assert len(command)<=1024 and command.isascii()
    raw,status=keys(t,command,None)
    assert graph(t)==old and state(t)[0]==before
    assert not any(select(raw,k) for k in ('NATIVE17','NATIVE18','NATIVE19','NATIVE20',
                                           'NATIVE21','DRAFT16','ACTIVE16','TRIAL21'))
    obs=one(raw,'NATIVE22')
    forwards,rc,n,valid,hits,accepted=obs
    proposal=select(raw,'DIRECT22')
    probes=select(raw,'PROBE22')
    assert forwards==1 and rc in range(4) and len(proposal)==n<=96
    assert len(probes)==9*valid and not (rc and valid)
    assert [p[0] for p in probes]==list(range(len(probes)))
    checks=item['public']+item['probes']
    assert hits==sum(p[1:]==([6,0,s] if y is None else [0,y,st])
                     for p,(_,s,y,st) in zip(probes,checks))
    assert accepted==(hits==9)
    actions,rows=select(raw,'ACTION19'),select(raw,'ROW19')
    admission=None
    if accepted:
        assert status==0 and actions==proposal and rows
        scope=one(raw,'SCOPE21')
        assert scope[:3]==[0,0,old['info'][2]+1]
        confirm='/admit '+str(item['public'][0][2])+' '
        _,bad=keys(t,confirm+num([1,*scope[1:]]),None)
        assert bad!=0 and graph(t)==old and state(t)[0]==before
        reply,admission=keys(t,confirm+num(scope),None)
        assert bool(select(reply,'ACTIVE16'))==(admission==0)
    else:
        assert status!=0 and not (actions or rows or select(raw,'SCOPE21'))
    after=graph(t)
    if admission==0:
        assert after['actions']==actions and after['rows']==rows and after['info'][2]==1
    else:
        assert after==old and state(t)[0]==before
    return dict(id=item['id'],request=item['request'],observations=obs,direct=proposal,probes=probes,
                actions=actions,rows=rows,status=status,admission=admission,after=after,
                job=state(t)[0],initial_state=before[5],
                inference_ms=one(raw,'INFER22')[0]/t.cycles_per_ms,
                verify_ms=one(raw,'VERIFY22')[0]/t.cycles_per_ms)


def dialogue(elf,dest,item):
    dest.mkdir(parents=True,exist_ok=False)
    disk=create(dest/'disk.raw')
    records=[[6,13,1],[-2,14,0],[4,15,1],[0,16,0],[3,17,0]]
    with boot(elf,disk,dest,'request') as t:
        ok(t,'/pause')
        keys(t,'/table 0 1 1 4')
        for row in records:
            keys(t,'/row 0 '+num(row))
        assert select(ok(t,'/export 0'),'ENTRY')==records
        t.shot(dest/'start.ppm')
        a=attempt(t,item)
        a['input']=[r[0] for r in records]
        t.shot(dest/'draft.ppm')
        records.append([-6,18,1])
        a['append']=append(t,records[-1])
        assert graph(t)==a['after'] and state(t)[1][3]==1
        persist(t,1)
        kill(t)
    with boot(elf,disk,dest,'restart') as t:
        assert one(ok(t,'/disk'),'DISK16')[:3]==[1,1,0]
        assert select(ok(t,'/export 0'),'ENTRY')==records
        assert graph(t)==a['after'] and state(t)[0]==a['append']
        a['post_boot']=append(t,[9,23,1])
        a['restored_forwards']=state(t)[1][3]
        assert a['restored_forwards']==0 and graph(t)==a['after']
        t.shot(dest/'restored.ppm')
        persist(t,2)
        kill(t)
    write(dest/'decision.json',a)
    return a


def score(a,goal,run,guest):
    from reflex.graph import lower
    assert goal['id']==a['id']
    a.update(correct=False,hidden=[0,len(goal['hidden'])],fresh=False,direct_correct=False)
    code=None if a['observations'][1] else guest(a['direct'])
    assert (code is not None)==a['observations'][3]
    if code is None:
        return
    host=lower(a['direct'])
    for case in goal['hidden']:
        xs,s,y,st=case
        got=run(code,xs,s)
        assert run(host,xs,s)[:4]==got[:4]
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
    reference=lower(goal['actions'])
    fresh=True
    for field,extra in [('job',[]),('append',[-6]),('post_boot',[9])]:
        xs.extend(extra)
        rc,answer,s,after,_=run(reference,xs,s)
        fresh &= rc==0 and after==xs and a[field][5:8]==[s,answer,0]
    a['fresh']=fresh
    a['correct']=fresh and a['direct_correct']


def main(elf,weights,panel,out):
    if not __debug__:
        raise SystemExit('enable assertions')
    out.mkdir(parents=True,exist_ok=False)
    seal=frozen(elf,weights,panel)
    write(out/'seal.json',seal)
    tasks=[{k:r[k] for k in ('id','request','public','probes')} for r in json.loads(panel.read_bytes())]
    assert len(tasks)==8 and len({r['id'] for r in tasks})==8
    attempts=[]
    for i,item in enumerate(tasks):
        print('direct',i,flush=True)
        attempts.append(dialogue(elf,out/str(i),item))
        write(out/'attempts.json',attempts)
    # Only after all eight guests have shut down, verify raw predictions.
    from ...native_modality_v17.corpus.build import engines
    from ...native_modality_v19.guest.test_lower import compile_subset
    assert frozen(elf,weights,panel)==seal
    with tempfile.TemporaryDirectory() as work:
        vm=engines(Path(work))[0]
        guest=compile_subset(Path(work))
        for a,goal in zip(attempts,json.loads(panel.read_bytes()),strict=True):
            score(a,goal,vm,guest)
    summary=dict(successes=sum(a['correct'] for a in attempts),
                 wrong_installs=sum(a['admission']==0 and not a['correct'] for a in attempts),
                 abstentions=sum(a['admission'] is None for a in attempts),
                 direct_correct=sum(a['direct_correct'] for a in attempts),
                 valid=sum(a['observations'][3] for a in attempts),proposals=len(attempts),
                 queries=sum(len(a['probes']) for a in attempts),
                 tasks=[{k:a[k] for k in ('id','observations','direct_correct','correct','hidden',
                                          'fresh','admission','restored_forwards')} for a in attempts])
    write(out/'scored.json',attempts)
    write(out/'summary.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
