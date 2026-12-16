"""Boat QEMU. Synthetic four-function workspace, crash, cold restore and contention."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import time

from reflex.workspace import create
from ...native_modality_v16.storage.crash import kill
from ..wire import Machine,Refused,ascii_words,pack,row_words,MAGIC,MAX


def transact(m,actions,commit=True):
    rev=m.state()['revision']
    m.request([1,rev,52])
    for seq,(op,*args) in enumerate(actions):
        result=m.request([op+256*seq,rev,52,*args])
    if not commit:
        return result
    return m.request([2,rev,52])


def reject(m,row,code):
    try:
        m.request(row)
    except Refused as e:
        assert e.status==code,(row,e.status)
    else:
        raise AssertionError(('accepted',row))


def graph(fid,mode,*ops):
    return [[12,fid,mode,0],*[[13,fid,o,a] for o,a in ops],[13,fid,22,0]]


def shape(f):
    return f['id'],f['modeCode'],f['seed'],f['tape'],f['lowering']


def values(s):
    return [f['result'] for f in s['functions']]


@contextmanager
def contention(directory):
    # Bounded concurrent CPU and sync-write pressure. No path outside the test directory.
    path=directory/'pressure'
    with subprocess.Popen([sys.executable,'-c','''
import hashlib,os,sys,time
deadline=time.monotonic()+120
with open(sys.argv[1],"xb") as f:
    data=bytes(256*1024)
    while time.monotonic()<deadline:
        for i in range(32):
            hashlib.sha256(data).digest()
        f.seek(0)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
''',str(path)]) as proc:
        try:
            yield
        finally:
            proc.terminate()
            proc.wait(timeout=10)


def exercise(elf,out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    out.mkdir(parents=True,exist_ok=False)
    disk=create(out/'synthetic.raw')
    legacy=disk.read_bytes()[:1024*512]
    report={}
    with Machine(elf,disk,202612) as m:
        assert m.terminal.command[m.terminal.command.index('-nic')+1]=='none'
        m.socket.sendall(b'bad'+struct.pack('<IIII',MAGIC,0,MAGIC,4097))
        assert not m.state()['revision']
        m.socket.sendall(pack([1,0,80])[:-1])
        time.sleep(2.2)
        assert not m.state()['tx']
        fields=[[11,i,k,*ascii_words(name,16)] for i,k,name in
                [(325,1,'Units'),(951,1,'Rate'),(743,3,'Day'),(119,2,'Note')]]
        # Deliberately allocate the eventual dependent first.
        s=transact(m,fields+graph(92,0,(2,173))+graph(18,1,(3,0),(24,743),(6,0),
            (13,0),(1,325),(1,951),(9,0),(2,0),(18,0),(7,0))+
            graph(73,1,(3,0),(1,325),(2,0),(14,0),(7,0))+graph(21,0,(1,951)))
        assert values(s)==[173,0,0,0]
        s=transact(m,graph(92,0,(23,18),(2,173),(8,0)))
        assert values(s)==[-173,0,0,0]
        old=s['functions']
        s=transact(m,[[15,i,1,1] for i in (18,73,92)])
        assert list(map(shape,s['functions']))==list(map(shape,old))
        assert s['functions'][3]==old[3]
        assert m.request([5,s['revision'],0,73,951])['selected']==[951,73]
        # Two competing writers at a common generation. Exactly one may win.
        def compete(_):
            try:
                return m.request([6,s['revision'],0,*row_words(s,[4,50,'2026-12-01','A'])])['revision']
            except Refused as e:
                assert e.status==2
                return 0
        with ThreadPoolExecutor(2) as workers:
            assert sorted(workers.map(compete,range(2)))==[0,s['revision']+1]
        s=m.state()
        assert values(s)==[27,200,1,0]
        reject(m,[6,s['revision'],0,*row_words(s,[MAX,2,'2026-12-31','overflow'])],6)
        assert m.state()==s
        for row in ([-1,50,'2026-12-31','refund'],[0,50,'2024-02-29','leap'],
                    [8,7,'2027-01-01','next']):
            s=m.request([6,s['revision'],0,*row_words(s,row)])
        assert values(s)==[-23,150,2,0]
        rev=s['revision']
        transact(m,[[19,92,1,2,178]],False)
        reject(m,[19,rev,52,92,1,2,501],2)
        assert m.request([3,rev,52])==s
        # A cycle or removing a referenced function cannot become durable.
        for change in ([[19,18,0,23,92]],[[17,18]]):
            transact(m,change,False)
            reject(m,[2,rev,52],1)
            assert m.request([3,rev,52])==s
        s=transact(m,[[23,21,951,325],[14,21,3,0]])
        assert values(s)==[-23,150,2,8] and not s['functions'][3]['visible']
        before=s
        s=transact(m,[[15,21,2,10]])
        s=transact(m,[[15,21,2,1]])
        time.sleep(2.3)
        timed=m.state()
        assert timed['functions'][3]['ticks']>=1
        assert list(map(shape,timed['functions']))==list(map(shape,before['functions']))
        s=transact(m,[[15,21,0,1]])
        assert s['functions'][3]['event']==0
        s=transact(m,[[19,92,1,2,174]])
        assert values(s)[0]==-24
        s=transact(m,[[21]])
        assert values(s)[0]==-23
        transact(m,[[15,18,0,1]],False)
        report['before_crash']=m.diagnostics()
        kill(m.terminal)
    assert legacy==disk.read_bytes()[:1024*512]
    with Machine(elf,disk,202612) as m:
        recovered=m.state()
        assert not recovered['tx'] and recovered['revision']==s['revision']
        assert recovered['functions']==s['functions'] and recovered['rows']==s['rows']
        reject(m,[2,s['revision'],52],2)
        samples=[]
        try:
            with contention(out):
                for i in range(12):
                    start=time.monotonic()
                    s=m.request([6,s['revision'],0,*row_words(s,[1,7,'2026-12-31','extra'])])
                    samples.append(round(1000*(time.monotonic()-start),3))
                    assert values(s)==[-23+7*(i+1),150+7*(i+1),3+i,8]
        finally:
            report.update(loaded_commits_ms=samples,under_load=m.diagnostics())
            (out/'diagnostics.json').write_text(json.dumps(report,indent=2)+'\n')
        assert report['under_load']['flushes']==36
        assert m.restart()==s
    assert legacy==disk.read_bytes()[:1024*512]
    report.update(boots=3,revision=s['revision'],restored_values=values(s),functions=4,
                  one_winner=True,duplicate_rejected=True,interrupted=True,overflow_atomic=True,
                  legacy_prefix_unchanged=True,workspace_sha256=hashlib.sha256(disk.read_bytes()).hexdigest())
    (out/'checks.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    exercise(*map(Path,sys.argv[1:]))
