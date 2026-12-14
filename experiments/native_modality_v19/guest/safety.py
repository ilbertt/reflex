"""Interrupt copies of the admitted control and test numerical edits after reboot."""
import gzip
import json
from pathlib import Path
import shutil
import struct
import sys
import zlib

from ...native_modality_v14.machine.transport import Terminal, restore, save
from ...native_modality_v14.study.guest import ok, one, select
from ...native_modality_v16.storage.crash import kill
from ...native_modality_v16.storage.disk import attach
from ...native_modality_v17.guest.demo import state
from ...native_modality_v18.retention import scan
from .demo import graph


# Only this isolated regression harness uses the low-level numerical editor.
# Switch the saved-size graph's LEN instruction to GET_STATE.
EDIT = '/rebind19 0 0 5 5 -2 -2 1 1 3 0 3'


def altered(before, word, rehash):
    # Format 3 ends in jobs[8192]. Two fixed workers follow the three-word header.
    b = bytearray(before[:-4])
    jobs = len(b)-8192*4
    obj = jobs+(3+400*2)*4
    view = memoryview(b)[obj:obj+(3+96*6+8)*4]
    assert struct.unpack_from('<3i',view)==(1,2,6)
    b[jobs+word*4]^=1
    if rehash:
        h=2166136261
        for c in view:
            h=((h^c)*16777619)&0xffffffff
        struct.pack_into('<I',b,jobs+(3+12)*4,h)
    return bytes(b)+struct.pack('<I',zlib.crc32(b))


def exercise(elf,out,previous=None):
    original=out/'size/disk.raw'
    folder=out/'safety'
    folder.mkdir(exist_ok=False)
    assert scan(original)==[2,3,4]
    trial=folder/'test.raw'
    def fresh():
        shutil.copyfile(original,trial)
        return attach(Terminal(elf,timeout=60), trial)
    report=dict(cuts=[],tamper={},restart=[])
    with fresh() as t:
        before=save(t)
        prior=graph(t)
        assert prior['actions'][3][:4]==[2,1,0,0]
        assert state(t)[1][3]==0
        ok(t,EDIT)
        assert save(t)==before
        assert one(t.request('/admit 6'),'DONE')[0]==7
        assert save(t)==before
        ok(t,EDIT)
        ok(t,'/row 0 11 8 1')
        ok(t,'/batch 1')
        assert one(t.request('/admit 5'),'DONE')[0]==2
        assert graph(t)==prior
        assert one(restore(t,before),'DONE')[0]==0
        assert graph(t)==prior and save(t)==before
        values={'generation':804,'length':805,'graph':806+3*6,'tail':806+95*6,
                'evidence':806+96*6+2,'column':806+96*6+6,
                'checksum':15,'artifact':3+16+1,'slot':803+587}
        for name,word in values.items():
            code=one(restore(t,altered(before,word,name not in ('checksum','artifact'))),'DONE')[0]
            assert code!=0 and save(t)==before,name
            report['tamper'][name]=code
        # A dead draft may never be admitted after a successful recovery.
        ok(t,EDIT)
        ok(t,'/recover')
        assert one(t.request('/admit 5'),'DONE')[0]==1
        assert graph(t)==prior and state(t)[1][3]==0
    for phase in range(-1,6):
        with fresh() as t:
            ok(t,EDIT)
            if phase>=0:
                ok(t,'/admit 5')
                changed=graph(t)
                assert changed['info'][2]==3
                assert changed['actions'][3][:4]==[3,1,0,0]
                assert state(t)[1][3]==0
            if phase>0:
                t.process.stdin.write(f'/cut {phase}\n'.encode())
                t.process.stdin.flush()
                assert t._line()==f'CUT16 {phase}'
            kill(t)
            with gzip.open(folder/f'cut{phase}.json.gz','wt') as f:
                json.dump(t.transcript,f)
        surviving=scan(trial)
        assert 3 in surviving and 4 in surviving
        latest=surviving[-1]
        assert latest in ({4} if phase<=3 else {5} if phase==5 else {4,5})
        with attach(Terminal(elf,timeout=60),trial) as t:
            assert one(ok(t,'/disk'),'DISK16')[:3]==[1,latest,0]
            assert graph(t)==(prior if latest==4 else changed)
            ok(t,'/previous')
            assert graph(t)==prior
            ok(t,'/recover')
            assert graph(t)==(prior if latest==4 else changed)
            assert state(t)[1][3]==0
            report['cuts'].append([phase,surviving])
    with fresh() as t:
        ok(t,EDIT)
        ok(t,'/admit 5')
        saved=state(t)[0][5]
        assert one(ok(t,'/persist'),'DISK16')[:3]==[1,5,0]
        kill(t)
    with attach(Terminal(elf,timeout=60),trial) as t:
        assert graph(t)==changed
        ok(t,'/row 0 11 8 1')
        ok(t,'/batch 1')
        job,sched=state(t)
        assert job[5:8]==[saved,saved,0] and sched[3]==0
        report['restart']=job
    if previous:
        # The v18.1 familiar control in live.tgz has a lowered worker, no graph.
        shutil.copyfile(previous,trial)
        with attach(Terminal(elf,timeout=60),trial) as t:
            job,sched=state(t)
            assert job[1] and job[6]==13 and not graph(t)['actions'] and sched[3]==0
            assert one(ok(t,'/disk'),'DISK16')[:3]==[1,3,0]
            assert one(ok(t,'/persist'),'DISK16')[:3]==[1,4,0]
            report['compatibility']=job
    (folder/'safety.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(report)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    exercise(*map(Path,sys.argv[1:]))
