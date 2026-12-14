"""Adversarial diagnostics on copies of the generated workspaces only."""
import argparse
import json
from pathlib import Path
import shutil
import struct
import tempfile
import zlib

from experiments.native_modality_v14.machine.transport import Terminal, restore, save
from experiments.native_modality_v14.study.guest import ok,one,select
from experiments.native_modality_v16.storage.disk import attach


def audit(elf,base):
    report=json.loads((base/'guest-demo.json').read_text())
    out={}
    for name,run in report.items():
        with tempfile.TemporaryDirectory() as work:
            copied=shutil.copyfile(base/name/'disk.raw',Path(work)/'copy.raw')
            with attach(Terminal(elf,timeout=45),copied) as t:
                assert one(ok(t,'/disk'),'DISK16')[:3]==[1,3,0]
                before=save(t)
                active=[attempt for attempt in run['attempts'] if attempt['admitted']]
                offset=len(before)-4-8192*4+3*4
                fields=struct.unpack_from('<16i',before,offset)
                assert fields[0]==bool(active)
                assert one(ok(t,'/jobs'),'SCHED16')[3]==0
                if not active:
                    out[name]=dict(installed=False,checks=0)
                    continue
                accepted=active[-1]
                # Stored decision words are marker, count, checksum, reserved.
                assert fields[10]==-17 and fields[11]==fields[15]==len(accepted['emitted'])
                program=[list(struct.unpack_from('<4i',before,offset+64+16*i)) for i in range(fields[15])]
                assert program==accepted['emitted']
                rejected={}
                for field,index in [('example',9),('tag',10),('length',11),('checksum',12),
                                    ('reserved',13),('size',15),('opcode',16),('inactive',399)]:
                    payload=bytearray(before[:-4])
                    payload[offset+index*4]^=1
                    mutated=bytes(payload)+struct.pack('<I',zlib.crc32(payload))
                    rc=one(restore(t,mutated),'DONE')[0]
                    assert rc!=0 and save(t)==before,field
                    rejected[field]=rc
                assert one(ok(t,'/jobs'),'SCHED16')[3]==0
                # Deliberately contradict the accepted example on a new draft.
                # This test is excluded from product timing and never commits data.
                rows=ok(t,'/program 0 0 '+accepted['prompt'])
                assert select(rows,'ROW17')==program and not select(rows,'ACTIVE16')
                assert save(t)==before
                answer=fields[9]
                wrong=0 if answer else 1
                assert one(t.request('/admit '+str(wrong)),'DONE')[0]==7
                assert save(t)==before
                out[name]=dict(installed=True,checks=len(rejected)+3,rejections=rejected,
                               persisted_numerical_rows=True,regenerated_same=True,contradiction_rejected=True)
    return out


if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    parser=argparse.ArgumentParser()
    parser.add_argument('elf',type=Path)
    parser.add_argument('base',type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())),indent=2,sort_keys=True))
