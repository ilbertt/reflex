"""Three fixed guest dialogues. Failed model responses are evidence, never patched."""
from contextlib import contextmanager
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import time

from experiments.native_modality_v14.machine.transport import Terminal
from experiments.native_modality_v14.study.guest import ok,one,select
from experiments.native_modality_v15.machine.graphics import graphical
from experiments.native_modality_v16.storage.disk import attach,create

HERE=Path(__file__).resolve().parents[1]
FIXTURE=json.loads((HERE/'corpus/guest.json').read_text())
WORDS=json.loads((HERE/'corpus/freeze.json').read_text())['wording']
PROMPTS={
    'primary':[s['request'] for s in FIXTURE['steps']],
    'alternate':[WORDS['total'][1],WORDS['energy'][1]],
    'seen':['Return the sum of all items.','Sum the squares of all values in xs.'],
}


def state(t):
    rows=ok(t,'/jobs')
    a,b=select(rows,'JOB16')
    assert a[0]==0 and b[0]==1 and not b[1]
    return a,one(rows,'SCHED16')


def keys(t,line,want=0):
    rows=t.type_line(line)
    code=one(rows,'DONE')[0]
    if want is not None:assert code==want,(line,rows[-5:])
    return rows,code


def num(row):return ' '.join(map(str,row))


def trial(elf,dest,prompts):
    dest.mkdir(parents=True,exist_ok=False)
    disk=create(dest/'disk.raw')
    data=dict(boot_ms=[],frames=[],attempts=[],write_ms=[],keyboard_lines=0)
    records=[r[:] for r in FIXTURE['rows']]

    @contextmanager
    def open_session(name):
        with tempfile.TemporaryDirectory() as work:
            t=attach(Terminal(elf,timeout=45),disk)
            with graphical(t,work,recording=dest/'frames') as guest:
                try:
                    data['boot_ms'].append(t.boot_ns/1e6)
                    assert one(ok(t,'/disk'),'DISK16')[0]==1
                    yield guest
                finally:
                    with gzip.open(dest/(name+'.json.gz'),'wt') as f:json.dump(t.transcript,f)
                    human=[s['line'] for s in t.transcript if s['direction']!='guest']
                    assert not any(line.startswith(('/save','/load ','/block ','/restore',
                                                    '/oracle ','/task ','/plan ')) for line in human)
                    data['keyboard_lines']+=sum(s['direction']=='keyboard' for s in t.transcript)

    def shot(t,label):
        name=f"{len(data['frames']):02}-{label}.ppm"
        t.shot(dest/name)
        data['frames'].append(name)

    def check_data(t):
        assert select(ok(t,'/export 0'),'ENTRY')==records

    def append(t,row):
        before,sched=state(t)
        keys(t,'/row 0 '+num(row))
        records.append(row)
        check_data(t)
        if before[1]:
            assert state(t)[0][3]==1
            ok(t,'/batch 1')
        after,now=state(t)
        assert not after[3] and now[2:4]==sched[2:4]
        return after

    def persist(t,gen):
        lines,_=keys(t,'/persist')
        status=one(lines,'DISK16')
        assert status[:3]==[1,gen,0] and not status[4],status
        data['write_ms'].append(one(lines,'WRITE16')[0]/t.cycles_per_ms)

    def request(t,i,at):
        prompt=prompts[i]
        expected=FIXTURE['steps'][i]
        before,sched=state(t)
        start=time.monotonic_ns()
        out,gen_rc=keys(t,f"/program 0 {FIXTURE['column']} {prompt}",None)
        job,col,passes,n,decoder_rc,invalid,queries=one(out,'NATIVE17')
        assert job==0 and col==FIXTURE['column'] and queries==sched[3]+1
        rows=select(out,'ROW17')
        assert len(rows)==n and all(len(r)==4 for r in rows)
        assert state(t)[0]==before  # speculative generation cannot modify the live slot
        shot(t,'proposal'+str(i))
        rc=None
        if not gen_rc:
            assert decoder_rc==invalid==0 and passes==n+1
            answer,rc=keys(t,"/admit "+str(expected['probe_result']),None)
            assert bool(select(answer,'ACTIVE16'))==(rc==0)
        else:
            assert gen_rc==7 and (decoder_rc or invalid)
        after,s=state(t)
        admitted=rc==0
        if not admitted:assert after==before
        assert s[3]==queries
        check_data(t)
        correct=bool(admitted and after[6]==expected[at] and after[5]==0 and not after[7])
        data['attempts'].append(dict(prompt=prompt,emitted=rows,passes=passes,
            decoder_status=decoder_rc,validation_status=invalid,admission_status=rc,
            inferred_ms=one(out,'INFER17')[0]/t.cycles_per_ms,
            validation_ms=one(out,'VALIDATE17')[0]/t.cycles_per_ms,
            entry_ms=(time.monotonic_ns()-start)/1e6,
            admitted=admitted,actual=after,expected=expected[at],correct=correct))
        shot(t,'decision'+str(i))

    with open_session('fresh') as t:
        assert state(t)[0][1]==0
        shot(t,'empty')
        ok(t,'/pause')
        keys(t,'/table 0 '+num(FIXTURE['types']))
        for row in records:keys(t,'/row 0 '+num(row))
        request(t,0,'initial')
        before=append(t,FIXTURE['append'])
        data['append']=before
        shot(t,'new-row')
        persist(t,1)
        request(t,1,'after_append')
        current=state(t)[0]
        persist(t,2)
        shot(t,'commit')
        t.process.kill()
        t.process.wait(timeout=10)

    with open_session('cold') as t:
        assert one(ok(t,'/disk'),'DISK16')[:3]==[1,2,0]
        assert state(t)[0]==current
        check_data(t)
        shot(t,'restored')
        ok(t,'/previous')
        assert state(t)[0]==before
        check_data(t)
        ok(t,'/recover')
        assert state(t)[0]==current
        check_data(t)
        data['restored']=current
        data['rollback']=True
        data['post_boot']=append(t,FIXTURE['post_boot'])
        data['restored_forwards']=state(t)[1][3]
        assert data['restored_forwards']==0
        shot(t,'post-boot')
        persist(t,3)
    data['frame_count']=len(list((dest/'frames').glob('*.ppm')))
    data['disk_sha256']=hashlib.sha256(disk.read_bytes()).hexdigest()
    a,b=FIXTURE['steps']
    data['workflow_correct']=bool(all(r['correct'] for r in data['attempts']) and
        before[6]==a['after_append'] and before[5]==before[7]==0 and
        data['post_boot'][6]==b['after_restart'] and data['post_boot'][5]==data['post_boot'][7]==0)
    return data


def main():
    if not __debug__:raise SystemExit('Enable assertions')
    parser=argparse.ArgumentParser()
    parser.add_argument('elf',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    report={}
    for name,prompts in PROMPTS.items():
        rec=trial(args.elf,args.out/name,prompts)
        report[name]=rec
        (args.out/'guest-demo.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
        print(name,rec['workflow_correct'],[item['admission_status'] for item in rec['attempts']],flush=True)


if __name__=='__main__':main()
