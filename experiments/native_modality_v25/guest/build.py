"""Inject Live into the verified v23 guest build, keeping COM1 and its disk slots."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

from ...native_modality_v23.guest import build as previous
from ...native_modality_v16.machine.build import derive

ROOT=Path(__file__).parent.resolve()
v17=previous.v17


def prepare(out,probe):
    previous.prepare(out,probe)
    # Measure poll gaps and sample status once *after* a missed deadline.
    # Preserve the original deadline, failure, and write fence.
    derive(out/'wait18.h',out/'wait18.h',[
        ('static int ata_stage;', 'static int ata_stage; static unsigned gap25,elapsed25,late25,maxFlush25,flushes25;'),
        ('ata_stage=data;', 'ata_stage=data;gap25=late25=elapsed25=0;'),
        ('if(now-start>=timeout){ata_reason=1;break;}', """if(now-last>gap25)gap25=(now-last>0xffffffffu)?0xffffffffu:(unsigned)(now-last);
        if(now-start>=timeout){
            elapsed25=(unsigned)((now-start)/tsc_ms);late25=ata_in(0x1f7);ata_reason=1;break;
        }"""),
        ('if(!!(s&8)==data)return 0;', """if(!!(s&8)==data){
            if(ata_op==0xe7&&data==0){
                unsigned us=(unsigned)((now-start)*1000/tsc_ms);
                if(us>maxFlush25)maxFlush25=us;
                flushes25++;
            }
            return 0;
        }""")])
    derive(out/'disk18.inc',out/'disk18.inc',[
        ('vals("WAIT18",why,3);', 'vals("WAIT18",why,3);\n        int detail25[]={(int)tsc_ms,(int)elapsed25,(int)gap25,(int)late25,(int)maxFlush25,(int)flushes25};\n        vals("CLOCK25",detail25,6);')])
    # The disk driver belongs to session.c. Reuse its ATA gates and the v18
    # three-slot format in a disjoint namespace, with an independent marker.
    store=(out/'store18.h').read_text()
    assert store.count('return 1+i*129;')==1 and store.count('0x36584652u')==2
    for old,new in (('REFLEX_STORE18_H','REFLEX_STORE25_H'),
                    ('store16_','live25_store_'),('s16_','live25_slot_'),
                    ('s18_','live25_slot_'),('return 1+i*129;','return 1024+i*129;'),
                    ('0x36584652u','0x354c5852u')):
        store=store.replace(old,new)
    (out/'store25.h').write_text(store)
    derive(out/'disk18.inc',out/'disk18.inc',[], '\n#include "disk25.inc"\n')
    derive(out/'terminal.c',out/'terminal.c',[
        ('void guest_main(void) {','''static void uart25_init(void), uart25_poll(void);
static int uart25_busy(void);
void guest_main(void) {'''),
        ('platform_init();startup16();','platform_init();startup16();uart25_init();'),
        ('desk_poll();jobs_poll();','desk_poll();jobs_poll();uart25_poll();'),
        ('if(rx_begin==rx_end){','if(rx_begin==rx_end&&uart25_busy())continue;\n        if(rx_begin==rx_end){'),
    ], '\n#include "transport25.inc"\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out-dir',type=Path,required=True)
    for k in ('source','include','asset','flag'):
        p.add_argument('--'+k,action='append',default=[])
    p.add_argument('--fixture',action='store_true')
    p.add_argument('--firmware-layout',action='store_true')
    a=p.parse_args()
    assets=list(a.asset)
    for version in range(18,24):
        weight=Path(os.environ[f'REFLEX_V{version}_STUDENT']).resolve(strict=True)
        if weight.read_bytes()[:4]!=f'R{version}S'.encode():
            raise ValueError(f'incorrect student {version}')
        assets.append(f'student{version}={weight}')
    if a.fixture:
        a.flag.append('-DCUT20_FIXTURE')
    includes=[a.out_dir,ROOT,*[ROOT.parents[1]/f'native_modality_v{n}'/'guest'
                               for n in range(23,19,-1)],
              ROOT.parents[1]/'native_modality_v19', ROOT.parents[1]/'native_modality_v18',
              *a.include]
    with patch.object(v17,'prepare',prepare):
        image=v17.build(a.out_dir,a.source,includes,assets,a.fixture,a.flag,a.firmware_layout)
        print(image.rename(image.with_name(image.name.replace('v17','v25'))))
