"""Layer G18 on the checked v17 build. All changes happen in build output."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch
from ..native_modality_v17.machine import build as v17

ROOT = Path(__file__).resolve().parent
prepare17 = v17.prepare
derive = v17.prior.derive


def prepare(out, probe):
    if probe:
        raise ValueError("G18 requires the full job and storage paths")
    prepare17(out, probe)
    derive(out/'snapshot15.inc', out/'snapshot15.inc', [
        ('#include "storage/disk.inc"', '#include "disk18.inc"')])
    driver = v17.V16/'storage/disk.inc'
    source = driver.read_text()
    wait = source[source.index('static int ata_wait('):source.index('static int ata_start(')]
    derive(driver, out/'disk18.inc', [
        ('#include "store.h"', '#include "store18.h"'),
        (wait, 'static int ata_op,ata_lba,ata_status,ata_phase;\n#include "wait18.h"\n'),
        ('ata_out(0x1f6,0xe0);', 'ata_lba=lba;ata_op=op;ata_out(0x1f6,0xe0);'),
        ('if(cut16!=phase)return;', 'ata_phase=phase;if(cut16!=phase)return;'),
        ('cut16=phase;', 'cut16=phase;ata_phase=0;'),
        ('vals("DISK16",info,5);', '''vals("DISK16",info,5);
    if(fault16){
        int detail[]={ata_phase,ata_op,ata_lba,ata_status};
        vals("IO18",detail,4);
        int why[]={ata_stage,(int)ata_reason,(int)ata_polls};
        vals("WAIT18",why,3);
    }''')])
    (out/'store18.h').write_bytes((ROOT/'storage/store.h').read_bytes())
    (out/'wait18.h').write_bytes((ROOT/'storage/wait.h').read_bytes())
    derive(out/'kernel.inc', out/'kernel.inc', [
        ('#include "guest/program.inc"', '#include "guest/program.inc"\n#include "guest/program18.inc"'),
        ('int native=command17(s);', 'int native=command18(s);if(native<0)native=command17(s);'),
        ('REFLEX / 17', 'REFLEX / 18')])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', type=Path, required=True)
    for k in ('source', 'include', 'asset', 'flag'):
        p.add_argument('--'+k, action='append', default=[])
    p.add_argument('--fixture', action='store_true')
    p.add_argument('--firmware-layout', action='store_true')
    a = p.parse_args()
    weight = Path(os.environ['REFLEX_V18_STUDENT']).resolve(strict=True)
    if weight.read_bytes()[:4] != b'R18S':
        raise ValueError("incorrect student")
    with patch.object(v17, 'prepare', prepare):
        image = v17.build(a.out_dir, a.source, [ROOT, *a.include],
                          [*a.asset, 'student18='+str(weight)], a.fixture, a.flag, a.firmware_layout)
        print(image.rename(image.with_name(image.name.replace('v17', 'v18'))))
