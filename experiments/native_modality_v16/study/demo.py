"""Human requests plus independent checks of guest computations and recovery.

Only QEMU device input/output crosses the boundary. The harness answers probes,
never sends an implementation, and never saves or restores a serial snapshot.
"""
import argparse
from contextlib import contextmanager
import gzip
import hashlib
import json
from pathlib import Path
import signal
import statistics
import tempfile
import time

from experiments.native_modality_v14.machine.transport import Terminal
from experiments.native_modality_v14.study.guest import ok, one, select
from experiments.native_modality_v15.machine.graphics import graphical
from experiments.native_modality_v15.study.oracle import apply,step
from experiments.native_modality_v15.study.run import (
    LEAVES, config, elapsed, scalar, stats, verify_leaves,
)
from ..storage.disk import create, attach

HERE=Path(__file__).parent
CASH=json.loads((HERE/'demo.json').read_text())
OTHER=json.loads((HERE.parent/'abi/demos.json').read_text())
TASKS=OTHER['tasks']


def fields(row):
    return ' '.join(map(str,row))


def keys(t,line):
    rows=t.type_line(line)
    assert one(rows,'DONE')[0]==0,(line,rows[-10:])
    return rows


def acquire(t):
    # Same acquisition as v15.study.run.acquire, without its final host save.
    config(t,True)
    items=[]
    for slot,prompt in enumerate(LEAVES):
        item=scalar(t,slot,prompt,lambda x,y,a:apply(slot,x,y))
        assert item['installed'],item
        items.append(item)
    verify_leaves(t)
    return items


def jobs(t):
    lines=ok(t,'/jobs')
    reports=select(lines,'JOB16')
    scheduler=one(lines,'SCHED16')
    assert [r[:2] for r in reports]==[[0,1],[1,1]],lines
    assert len(scheduler)==5 and all(len(r)==10 for r in reports), lines
    return dict(pending=[r[3] for r in reports],completed=[r[4] for r in reports],
                state=[r[5] for r in reports],results=[r[6] for r in reports],
                statuses=[r[7] for r in reports],fuel=[r[8] for r in reports],
                weights=[r[9] for r in reports],paused=scheduler[0],
                preference=scheduler[1],policy_forwards=scheduler[2],
                job_forwards=scheduler[3],bytes=scheduler[4])


def check_jobs(t,stage):
    current=jobs(t)
    assert current['results']==[task[stage] for task in TASKS],(stage,current)
    assert current['statuses']==[0,0],current
    return current


def delta(a,b):
    return [x-y for x,y in zip(a,b,strict=True)]


def run(image,out):
    out.mkdir(parents=True,exist_ok=True)
    disk=create(out/'disk.raw')
    data=dict(boots=[],frames=[],events=[],tasks=[],reports=[],commits=[],policies=[],keyboard=[])
    records=[row[:] for row in CASH['rows']]

    @contextmanager
    def session(name):
        with tempfile.TemporaryDirectory() as work:
            term=attach(Terminal(image,timeout=45),disk)
            with graphical(term,work,recording=out/'frames') as t:
                try:
                    info=ok(t,'/disk')
                    status=one(info,'DISK16')
                    assert status[0] and not status[4],status
                    assert status[1]==(0 if name=='new' else 2),status
                    if name!='new':assert not status[2],status
                    data['boots'].append(dict(name=name,disk=status,boot_ms=t.boot_ns/1e6,
                        mount_ms=one(info,'RECOVERY16')[0]/t.cycles_per_ms))
                    yield t
                finally:
                    with gzip.open(out/(name+'.json.gz'),'wt') as f:
                        json.dump(t.transcript,f)
                    commands=[r['line'] for r in t.transcript if r['direction']=='keyboard']
                    data['keyboard'].append(dict(name=name,lines=len(commands),
                        characters=sum(len(c)+1 for c in commands)))
                    assert all(not r.get('line','').startswith(('/save','/load ','/block ','/restore','/oracle '))
                               for r in t.transcript if r['direction']!='guest')

    def frame(t,label):
        file=f"{len(data['frames']):02}-{label}.ppm"
        t.shot(out/file)
        data['frames'].append(file)

    def verify(t):
        assert select(ok(t,'/export 0'),'ENTRY')==records

    def event(t,lines,want):
        receipts=select(lines,'RESULT15')
        assert {k:v for k,rc,v,*_ in receipts if rc==0}==want,(lines,want)
        for r,c in zip(receipts,select(lines,'TIME15'),strict=True):
            data['events'].append(dict(report=r[0],value=r[2],version=r[3],forwards=r[4],
                                       guest_us=c[0]*1000/t.cycles_per_ms))

    def report(t,k,fixture,stage):
        begin=len(t.transcript)
        lines=keys(t,'/plan '+fixture['request'])
        first=one(lines,'PROPOSE')
        answers=[]
        while select(lines,'ASK15'):
            assert len(answers)<3
            a,b,c,carry=one(lines,'ASK15')
            answer=step(fixture['plan'],(a,b,c),carry)
            answers.append(answer)
            lines=keys(t,'/reply '+str(answer))
        plan=one(lines,'OFFER')
        style,auto,left,right=one(lines,'VIEW15')
        assert auto==1 and [left,right]==plan[:2],lines
        lines=keys(t,'/keep')
        assert one(lines,'LIVE')==plan
        event(t,lines,{k:fixture[stage]})
        data['reports'].append(dict(index=k,request=fixture['request'],first=first,selected=plan,
            answers=answers,style=style,auto=auto,handles=[left,right],entry_ms=elapsed(t,begin)))

    def persist(t,gen):
        lines=keys(t,'/persist')
        status=one(lines,'DISK16')
        assert status[:3]==[1,gen,0] and not status[4],status
        data['commits'].append(dict(generation=gen,ms=one(lines,'WRITE16')[0]/t.cycles_per_ms))

    with session('new') as t:
        frame(t,'empty')
        data['acquired']=acquire(t)
        ok(t,'/mode 4')
        types=fields(CASH['types'])
        keys(t,'/table 0 '+types)
        keys(t,f'/import 0 1 {types} {len(records)}')
        for row in records:keys(t,'/entry 0 '+fields(row))
        keys(t,'/commit-table 0')
        verify(t)
        frame(t,'imported')
        for k,r in enumerate(CASH['reports']):
            if k: keys(t,f'/report {k}')
            report(t,k,r,'initial')
            frame(t,f'report{k}')
        keys(t,'/pause')
        for task in TASKS:
            j=task['job']
            start=len(t.transcript)
            keys(t,f"/task {j} {task['column']} {task['request']}")
            keys(t,f"/admit {task['probe']}")
            data['tasks'].append(dict(job=j,request=task['request'],probe=task['probe'],
                entry_ms=elapsed(t,start)))
        data['initial']=check_jobs(t,'initial')
        frame(t,'jobs')
        persist(t,1)
        edit=CASH['edit']
        records[edit[0]]=edit[1:]
        lines=keys(t,'/edit '+fields(edit))
        event(t,lines,{k:r['after_edit'] for k,r in enumerate(CASH['reports'])})
        assert jobs(t)['pending']==[1,1]
        ok(t,'/batch 2')
        data['edited']=check_jobs(t,'after_edit')
        verify(t)
        frame(t,'edited')

        # Use the same backlog for each policy, with both jobs eligible throughout.
        for j in range(2):ok(t,f'/queue {j} 300')
        for i,prompt in enumerate(OTHER['priorities']):
            before=jobs(t)
            keys(t,'/policy '+prompt)
            selected=jobs(t)
            assert selected['pending']==before['pending'] and selected['preference']==i,selected
            start=time.monotonic_ns()
            ok(t,'/batch 40')
            elapsed_ms=(time.monotonic_ns()-start)/1e6
            after=jobs(t)
            work=delta(after['completed'],selected['completed'])
            assert work==[[20,20],[30,10],[10,30]][i],(prompt,work,after)
            data['policies'].append(dict(prompt=prompt,selected=selected,after=after,
                completed=work,batch_ms=elapsed_ms,steps_per_s=sum(work)*1000/elapsed_ms,
                jain=sum(work)**2/(2*sum(x*x for x in work))))
            frame(t,f'policy{i}')
        for j in range(2):ok(t,f'/canceljob {j}')

        # Background progress while handling the interactive change and refreshes.
        for j in range(2):ok(t,f'/queue {j} 50000')
        before=jobs(t)
        ok(t,'/resume')
        tick=time.monotonic_ns()
        report(t,1,CASH['change'],'after_edit')
        verify(t)
        latency=[]
        for _ in range(10):
            start=len(t.transcript)
            lines=ok(t,'/refresh')
            latency.append(elapsed(t,start))
            event(t,lines,{1:CASH['change']['after_edit']})
        keys(t,'/pause')
        busy_ms=(time.monotonic_ns()-tick)/1e6
        after=jobs(t)
        work=delta(after['completed'],before['completed'])
        assert min(work)>0 and min(after['pending'])>0,(work,after)
        data['background']=dict(steps=work,wall_ms=busy_ms,steps_per_s=sum(work)*1000/busy_ms,
            refresh_ms=latency,median_refresh_ms=statistics.median(latency))
        frame(t,'rule')
        for j in range(2):ok(t,f'/canceljob {j}')
        records.append(CASH['append'])
        lines=keys(t,'/row 0 '+fields(records[-1]))
        event(t,lines,{0:CASH['reports'][0]['after_append'],1:CASH['change']['after_append']})
        ok(t,'/batch 2')
        data['appended']=check_jobs(t,'after_append')

        ok(t,'/queue 0 3')
        ok(t,'/queue 1 4')
        keys(t,'/fail 0')
        ok(t,'/batch 8')
        fault=jobs(t)
        assert fault['statuses']==[5,0] and fault['pending']==[0,0],fault
        assert fault['completed'][1]==data['appended']['completed'][1]+4,fault
        assert fault['results'][1]==TASKS[1]['after_append']
        assert fault['state']==data['appended']['state']
        verify(t)
        data['fault']=fault
        frame(t,'isolated')
        ok(t,'/queue 0 1')
        ok(t,'/batch 1')
        check_jobs(t,'after_append')
        ok(t,'/queue 0 9')
        ok(t,'/queue 1 12')
        frozen=jobs(t)
        assert frozen['pending']==[9,12] and frozen['paused']==1,frozen
        data['before_restart']=frozen
        data['report_work']=stats(t)
        persist(t,2)
        frame(t,'committed')
        t.process.kill()
        assert t.process.wait(timeout=10)==-signal.SIGKILL

    with session('cold') as t:
        restored=jobs(t)
        data['recovered']=restored
        for key in ('pending','completed','state','results','statuses','paused','preference'):
            assert frozen[key]==restored[key],(key,frozen,restored)
        verify(t)
        verify_leaves(t)
        assert not stats(t)['forwards']
        frame(t,'recovered')
        ok(t,'/batch 21')
        drained=check_jobs(t,'after_append')
        assert drained['pending']==[0,0] and delta(drained['completed'],restored['completed'])==[9,12]
        keys(t,'/resume')
        records.append(CASH['post_boot'])
        lines=keys(t,'/row 0 '+fields(records[-1]))
        event(t,lines,{0:CASH['reports'][0]['post_boot'],1:CASH['change']['post_boot']})
        end=time.monotonic()+3
        while True:
            final=jobs(t)
            if final['pending']==[0,0]:break
            assert time.monotonic()<end,final
            time.sleep(.025)
        final=check_jobs(t,'post_boot')
        assert delta(final['completed'],drained['completed'])==[1,1]
        assert final['job_forwards']==restored['job_forwards']
        assert final['policy_forwards']==restored['policy_forwards']
        assert not stats(t)['forwards']
        verify(t)
        data['post_boot']=final
        frame(t,'new-row')
        persist(t,3)

    data['frame_count']=len(list((out/'frames').glob('*.ppm')))
    data['disk_bytes']=disk.stat().st_size
    data['disk_sha256']=hashlib.sha256(disk.read_bytes()).hexdigest()
    (out/'demo.json').write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    print('cash drawer, generated contexts, failure and direct restart verified',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('image',type=Path)
    p.add_argument('out',type=Path)
    run(**vars(p.parse_args()))
