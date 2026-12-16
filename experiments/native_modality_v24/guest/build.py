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
    # The disk driver belongs to session.c. Reuse its ATA gates and the v18
    # three-slot format in a disjoint namespace, with an independent marker.
    store=(out/'store18.h').read_text()
    assert store.count('return 1+i*129;')==1 and store.count('0x36584652u')==2
    for old,new in (('REFLEX_STORE18_H','REFLEX_STORE24_H'),
                    ('store16_','live24_store_'),('s16_','live24_slot_'),
                    ('s18_','live24_slot_'),('return 1+i*129;','return 1024+i*129;'),
                    ('0x36584652u','0x344c5852u')):
        store=store.replace(old,new)
    (out/'store24.h').write_text(store)
    derive(out/'disk18.inc',out/'disk18.inc',[], '\n#include "disk24.inc"\n')
    derive(out/'terminal.c',out/'terminal.c',[
        ('void guest_main(void) {','''static void uart24_init(void), uart24_poll(void);
static int uart24_busy(void);
void guest_main(void) {'''),
        ('platform_init();startup16();','platform_init();startup16();uart24_init();'),
        ('desk_poll();jobs_poll();','desk_poll();jobs_poll();uart24_poll();'),
        ('if(rx_begin==rx_end){','if(rx_begin==rx_end&&uart24_busy())continue;\n        if(rx_begin==rx_end){'),
    ], '\n#include "transport24.inc"\n')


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
        print(image.rename(image.with_name(image.name.replace('v17','v24'))))
