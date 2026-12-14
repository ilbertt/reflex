"""Post-hoc illustration of the two successful wording.high phrasings.

This run was selected after scoring. It demonstrates rebinding a learned
maximum to a different input column. It is not a new held-out result.
"""
import argparse
from contextlib import contextmanager
import gzip
import hashlib
import json
from pathlib import Path
import signal
import tempfile
import time

from experiments.native_modality_v14.machine.transport import Terminal
from experiments.native_modality_v14.study.guest import ok,one,select
from experiments.native_modality_v15.machine.graphics import graphical
from experiments.native_modality_v16.storage.disk import attach,create
from .demo import WORDS,keys,num,state


def run(elf,out):
    out.mkdir(parents=True,exist_ok=True)
    disk=create(out/'disk.raw')
    data=dict(post_hoc=True,scored=False,family='high',success=False,
              scope='Two phrasings of one familiar algorithm, selected after scoring. '
                    'The operator changes the column binding.',
              boots=[],attempts=[],events=[],frames=[],write_ms=[],keyboard=[])
    records=[[9,20,1],[23,17,1],[-4,42,0]]

    @contextmanager
    def session(name):
        with tempfile.TemporaryDirectory() as work:
            t=attach(Terminal(elf,timeout=45),disk)
            with graphical(t,work,recording=out/'frames'):
                try:
                    disk_info=ok(t,'/disk')
                    fields=one(disk_info,'DISK16')
                    assert fields[0]==1 and not fields[4]
                    assert fields[1]==(0 if name=='new' else 1)
                    if name=='cold':assert fields[2]==0
                    data['boots'].append(dict(name=name,disk=fields,boot_ms=t.boot_ns/1e6,
                        mount_ms=one(disk_info,'RECOVERY16')[0]/t.cycles_per_ms))
                    yield t
                finally:
                    with gzip.open(out/(name+'.json.gz'),'wt') as f:json.dump(t.transcript,f)
                    data['keyboard'].extend(r['line'] for r in t.transcript if r['direction']=='keyboard')
                    assert all(r['line'] in ('/jobs','/export 0','/disk')
                               for r in t.transcript if r['direction']=='human')

    def frame(t,label):
        name=f"{len(data['frames']):02}-{label}.ppm"
        t.shot(out/name)
        data['frames'].append(name)

    def verify(t):
        assert select(ok(t,'/export 0'),'ENTRY')==records

    def request(t,column):
        prompt=WORDS['high'][column]
        before,sched=state(t)
        start=time.monotonic_ns()
        rows,rc=keys(t,f'/program 0 {column} '+prompt,None)
        job,col,passes,n,decoder_rc,invalid,queries=one(rows,'NATIVE17')
        assert (job,col,queries)==(0,column,sched[3]+1)
        program=select(rows,'ROW17')
        assert n==len(program)
        frame(t,f'proposal-{column}')
        assert state(t)[0]==before
        status=None
        if not rc:
            assert not decoder_rc and not invalid and passes==n+1
            reply,status=keys(t,'/admit 4',None)  # Maximum of [2,-3,4,0].
            assert bool(select(reply,'ACTIVE16'))==(status==0)
        else:
            assert rc==7 and (decoder_rc or invalid)
        after,sched=state(t)
        assert sched[3]==queries
        if status!=0:assert after==before
        expected=max(r[column] for r in records)
        correct=status==0 and after[1:4]==[1,column,0] and after[5:8]==[0,expected,0]
        data['attempts'].append(dict(id=f'wording.high.{column}',prompt=prompt,column=column,
            program=program,passes=passes,decoder_status=decoder_rc,validation_status=invalid,
            admission_status=status,expected=expected,observed=after,correct=correct,
            inferred_ms=one(rows,'INFER17')[0]/t.cycles_per_ms,
            keyboard_to_decision_ms=(time.monotonic_ns()-start)/1e6))
        verify(t)
        frame(t,f'decision-{column}')

    def append(t,row,column,label):
        old,prior=state(t)
        keys(t,'/row 0 '+num(row))
        records.append(row)
        until=time.monotonic()+3
        while True:
            current,sched=state(t)
            if not current[3]:break
            if time.monotonic()>=until:raise TimeoutError('undelivered table event')
            time.sleep(.025)
        assert prior[2:4]==sched[2:4] and not sched[0]
        if old[1]:assert current[4]-old[4]==int(not current[7])
        expected=max(r[column] for r in records)
        data['events'].append(dict(label=label,column=column,row=row,observed=current,
            expected=expected,correct=current[1:4]==[1,column,0] and current[5:8]==[0,expected,0],
            additional_forwards=sched[3]-prior[3]))
        verify(t)
        frame(t,label)
        return current

    def persist(t,gen):
        lines,_=keys(t,'/persist')
        assert one(lines,'DISK16')[:3]==[1,gen,0]
        data['write_ms'].append(one(lines,'WRITE16')[0]/t.cycles_per_ms)

    with session('new') as t:
        assert not state(t)[0][1]
        frame(t,'empty')
        keys(t,'/table 0 1 1 4')
        for row in records:keys(t,'/row 0 '+num(row))
        frame(t,'readings')
        request(t,0)
        append(t,[29,28,0],0,'updated-x')
        request(t,1)
        saved=append(t,[30,57,1],1,'updated-y')
        persist(t,1)
        frame(t,'committed')
        t.process.kill()
        assert t.process.wait(timeout=10)==-signal.SIGKILL

    with session('cold') as t:
        current,sched=state(t)
        assert saved==current and sched[2:4]==[0,0]
        data['restored']=current
        verify(t)
        frame(t,'restored')
        append(t,[47,81,1],1,'post-boot')
        data['restored_forwards']=state(t)[1][3]
        assert data['restored_forwards']==0
        persist(t,2)
    data['frame_count']=len(list((out/'frames').glob('*.ppm')))
    data['disk_sha256']=hashlib.sha256(disk.read_bytes()).hexdigest()
    data['success']=all(r['correct'] for r in data['attempts']+data['events'])
    (out/'illustration.json').write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    print('Post-hoc column rebinding (excluded from benchmark):',data['success'],flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    parser=argparse.ArgumentParser()
    parser.add_argument('elf',type=Path)
    parser.add_argument('out',type=Path)
    run(**vars(parser.parse_args()))
