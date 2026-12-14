"""Link a task-only R16 decoder into the v16 runtime. No historical edits."""
import argparse
import hashlib
import os
from pathlib import Path
import struct
from experiments.native_modality_v16.machine import build as prior

ROOT=Path(__file__).resolve().parents[1]
V16=ROOT.parent/'native_modality_v16'
PREPARE=prior.prepare


def prepare(out,probe):
    PREPARE(out,probe)
    if probe:
        return
    prior.derive(V16/'kernel.inc',out/'kernel.inc',[
        ('static u64 next16,redraw16;', '''static u64 next16,redraw16;
#include "guest/program.inc"'''),
        ('REFLEX / 16','REFLEX / 17'),
        ('''        if(lower16(&fresh,j->decision,0)||memcmp(&fresh,&j->p,sizeof(fresh))||
           example16(j,&answer)||answer!=j->answer)return STALE;''',
         '''        if(j->decision[0]==MARK17){
            if(check17(j))return STALE;
        }else if(lower16(&fresh,j->decision,0)||memcmp(&fresh,&j->p,sizeof(fresh)))return STALE;
        if(example16(j,&answer)||answer!=j->answer)return STALE;'''),
        ('static int jobs_command(char *s){','''static int jobs_command(char *s){
    int native=command17(s);
    if(native>=0)return native;'''),
    ])


def build(out,sources,includes,assets,fixture,flags,firmware):
    probe=fixture and os.environ.get('REFLEX_V17_PROBE')=='1'
    if not probe:
        weight=Path(os.environ['REFLEX_V17_STUDENT']).resolve(strict=True)
        words=4096+4096*96+41*96+262*96+22*96+96*96+96+22*96+22+240*96+240
        if weight.stat().st_size!=16+words*4 or weight.read_bytes()[:16]!=struct.pack('<4sIII',b'R17S',1,96,40):
            raise ValueError('incompatible guest.bin')
        assets=[*assets,'student17='+str(weight)]
    # Limit the preparation hook to the build call. V16 paths and its ordered asset
    # list stay unchanged, permitting reconstruction from the public base tensors.
    previous=os.environ.get('REFLEX_V16_PROBE')
    os.environ['REFLEX_V16_PROBE']='1' if probe else '0'
    prior.prepare=prepare
    try:
        path=prior.build(out,sources,[ROOT,*includes],assets,fixture,[*flags,'-fno-math-errno'],firmware)
        return path.replace(path.with_name(path.name.replace('reflex-v16','reflex-v17')))
    finally:
        prior.prepare=PREPARE
        if previous is None:del os.environ['REFLEX_V16_PROBE']
        else:os.environ['REFLEX_V16_PROBE']=previous


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out-dir',type=Path,required=True)
    for k in ('source','include','asset','flag'):
        p.add_argument('--'+k,action='append',default=[])
    p.add_argument('--fixture',action='store_true')
    p.add_argument('--firmware-layout',action='store_true')
    a=p.parse_args()
    file=build(a.out_dir,a.source,a.include,a.asset,a.fixture,a.flag,a.firmware_layout)
    with file.open('rb') as f:
        print(file,file.stat().st_size,hashlib.file_digest(f,'sha256').hexdigest())
