"""Boat. Exercise both ATA paths and the full-width C/Wire row bound."""
import json
from pathlib import Path
import subprocess
import sys
import time

from ...native_modality_v14.study.guest import ok,one,select
from .smoke import Machine,contention,transact,graph,reject,ascii_words,row_words
from ..wire import unpack


class Harness:
    def __init__(self,process):
        self.p=process

    def request(self,w):
        print(len(w),*w,file=self.p.stdin,flush=True)
        return unpack(list(map(int,self.p.stdout.readline().split())))

    def state(self):
        return self.request([0,0,0])

    def control(self,signal):
        print(signal,file=self.p.stdin,flush=True)
        return unpack(list(map(int,self.p.stdout.readline().split())))


def capacity(binary):
    with subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
        try:
            m=Harness(proc)
            s=transact(m,[[11,100+i,2,*ascii_words('Text'+str(i),16)] for i in range(6)]
                         +graph(55,1,(3,0),(2,1),(7,0))+[[15,55,1,1]])
            rows=[]
            for i in range(256):
                rows.append([f'row{i:03} column{j:03}' for j in range(6)])
                s=m.request([6,s['revision'],0,*row_words(s,rows[-1])])
            assert s['rows']==rows and s['result']==256
            reject(m,[6,s['revision'],0,*row_words(s,rows[-1])],4)
            assert m.control(-2)==s
            prior=m.request([4,s['revision'],0])
            assert prior['rows']==rows[:-1] and prior['result']==255
            m.control(-3)
            reject(m,[6,prior['revision'],0,*row_words(s,rows[-1])],10)
            assert m.control(-2)==prior
            m.control(-3)
            assert m.request([6,prior['revision'],0,*row_words(s,rows[-1])])['rows']==rows
        finally:
            proc.stdin.close()
        assert proc.wait(timeout=10)==0
    return dict(rows=256,text_cells=1536,full_rejected=True,failed_save_atomic=True,undo=True)


def exercise(elf,out,binary):
    if not __debug__:
        raise RuntimeError('Assertions required')
    out.mkdir(parents=True,exist_ok=False)
    report={'harness':capacity(binary)}
    disk=out/'combined.raw'
    with Machine(elf,disk,202612) as m:
        t=m.terminal
        ok(t,'/pause')
        ok(t,'/table 0 1 1 4')
        ok(t,'/row 0 3 1 1')
        ok(t,'/row 0 -1 2 0')
        s=transact(m,[[11,128,1,*ascii_words('Count',16)]]
                     +graph(55,1,(3,0),(1,128),(7,0))+[[15,55,1,1]])
        records=[]
        try:
            with contention(out):
                for i in range(16):
                    begin=time.monotonic_ns()
                    lines=ok(t,'/persist')
                    wall=(time.monotonic_ns()-begin)/1e6
                    assert one(lines,'DISK16')[:3]==[1,i+1,0]
                    s=m.request([6,s['revision'],0,i])
                    assert s['result']==i*(i+1)//2
                    records.append(dict(legacy_wall_ms=round(wall,3),
                                        legacy_guest_ms=round(one(lines,'WRITE16')[0]/t.cycles_per_ms,3),
                                        personal_wall_ms=round(m.elapsed[-1],3)))
        finally:
            report.update(loaded_commits=records,diag=m.diagnostics())
            (out/'measurements.json').write_text(json.dumps(report,indent=2)+'\n')
            (out/'legacy.json').write_text(json.dumps(t.transcript)+'\n')
        assert report['diag']['flushes']==99
        assert m.restart()==s
        t=m.terminal
        assert one(ok(t,'/disk'),'DISK16')[:3]==[1,16,0]
        assert select(ok(t,'/export 0'),'ENTRY')==[[3,1,1],[-1,2,0]]
        ok(t,'/previous')
        assert m.state()==s
        ok(t,'/recover')
        assert m.state()==s
    report.update(legacy_recovery=True,isolated=True)
    (out/'checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    exercise(*map(Path,sys.argv[1:]))
