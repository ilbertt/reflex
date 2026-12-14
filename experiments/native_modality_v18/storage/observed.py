"""Verify the actual failed v18 /persist and exercise the updated wait path."""
import gzip
import json
from pathlib import Path
import shutil
import sys
from ..retention import scan, attach, Terminal, ok, one, kill
from ...native_modality_v14.study.guest import select


def recovery(elf, source, out):
    out.mkdir(exist_ok=False)
    disk = source/'disk.raw'
    transcript = json.loads(gzip.decompress((source/'fresh.json.gz').read_bytes()))
    lines = [r['line'] for r in transcript]
    assert 'IO18 0 231 0 192' in lines and scan(disk)==[1]
    ticks = int(next(s.split()[2] for s in lines if s.startswith('REFLEX14 READY ')))
    elapsed = int([s.split()[1] for s in lines if s.startswith('WRITE16 ')][-1])
    assert elapsed < 500*ticks
    records = [[6,13,1],[-2,14,0],[4,15,1],[-5,16,0]]
    durations = []
    for i in range(3):
        path = Path(shutil.copyfile(disk,out/f'copy{i}.raw'))
        with attach(Terminal(elf,timeout=60),path) as t:
            assert one(ok(t,'/disk'),'DISK16')[:3]==[1,1,0]
            assert select(ok(t,'/export 0'),'ENTRY')==records
            for gen in range(2,22):
                lines=ok(t,'/persist')
                assert one(lines,'DISK16')[:3]==[1,gen,0]
                durations.append(one(lines,'WRITE16')[0]/t.cycles_per_ms)
            kill(t)
        assert scan(path)==[19,20,21]
        with attach(Terminal(elf,timeout=60),path) as t:
            assert one(ok(t,'/disk'),'DISK16')[:3]==[1,21,0]
            ok(t,'/previous')
            assert select(ok(t,'/export 0'),'ENTRY')==records
    evidence=dict(original_cycles=elapsed,cycles_per_ms=ticks,write_ms=durations,
                  commits=len(durations),recovered_copies=3)
    print('Recovered 3 captured disks, verified',len(durations),'commits, max ms',max(durations))
    (out/'flush.json').write_text(json.dumps(evidence,indent=2)+'\n')


if __name__=='__main__':
    recovery(*map(Path,sys.argv[1:]))
