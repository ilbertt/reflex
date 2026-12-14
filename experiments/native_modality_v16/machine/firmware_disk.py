"""Independently boot the committed demo disk under OVMF, with no UART load."""
from pathlib import Path
import json
import shutil
import sys
import tempfile
from experiments.native_modality_v14.machine.transport import FirmwareTerminal
from experiments.native_modality_v14.study.guest import ok,one,select
from experiments.native_modality_v15.machine.graphics import graphical
from ..storage.disk import attach


def check(root,rom):
    with tempfile.TemporaryDirectory() as work:
        nv=shutil.copyfile(rom/'edk2-i386-vars.fd',Path(work)/'vars.fd')
        copy=Path(work)/'backup.raw'
        shutil.copyfile(root/'demo/disk.raw',copy)
        base=FirmwareTerminal(root/'reflex-v16-uefi.img',rom,nv)
        with graphical(attach(base,copy),work) as t:
            rows=ok(t,'/disk')
            info=one(rows,'DISK16')
            assert info==[1,3,0,57416,0],info
            display=one(ok(t,'/inspect'),'DISPLAY')
            assert display in ([1,1,1],[2,1,1])
            jobs=select(ok(t,'/jobs'),'JOB16')
            assert [j[6] for j in jobs]==[6400,4],jobs
            assert one(ok(t,'/stats'),'STATS15')[0]==0
            values=[]
            for k in range(2):
                ok(t,f'/report {k}')
                values.append(one(ok(t,'/refresh'),'RESULT15')[2])
            assert values==[1445,700]
            t.shot(root/'firmware.ppm')
            assert one(ok(t,'/persist'),'DISK16')[:3]==[1,4,0]
            return dict(boot_ms=t.boot_ns/1e6,mount_ms=one(rows,'RECOVERY16')[0]/t.cycles_per_ms,
                        reports=values,background=[j[6] for j in jobs],generation=info[1],
                        display=display,new_generation=4)
if __name__=='__main__':
    root,rom=map(Path,sys.argv[1:])
    report=check(root,rom)
    (root/'firmware.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
