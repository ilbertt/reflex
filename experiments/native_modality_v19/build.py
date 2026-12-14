"""Layer G19 on the v18.1 guest without changing the historical builds."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

from ..native_modality_v18 import build as previous

ROOT = Path(__file__).parent.resolve()
v17 = previous.v17
derive = previous.derive


def prepare(out, probe):
    previous.prepare(out, probe)
    # Share G18's simultaneous-copy primitive. The v19 slot allows the entire
    # 96-row ABI instead of the smaller sequential head's 40-row limit.
    edge = (previous.ROOT/'guest/program18.inc').read_text()
    edge = edge[edge.index('static int put18('):edge.index('static int lower18(')]
    (out/'edge19.inc').write_text(edge.replace('put18(', 'put19(').replace(
        'edge18(', 'edge19(').replace('>=L17', '>=R16_ROWS'))
    derive(out/'kernel.inc', out/'kernel.inc', [
        ('struct pool16 {', '''struct graph19 {
    int version, generation, n, rows[96][6], confirm[8];
};
struct pool16 {'''),
        ('struct worker16 jobs[2];', 'struct worker16 jobs[2]; struct graph19 graphs[2];'),
        ('#include "guest/program18.inc"', '''#include "guest/program18.inc"
#include "edge19.inc"
#include "guest/program19.inc"'''),
        ('int native=command18(s);', 'int native=command19(s);if(native<0)native=command18(s);'),
        ('struct worker16 *j=q.jobs+i;', '''struct worker16 *j=q.jobs+i;
        if(check19(j,q.graphs+i))return STALE;'''),
        ('if(j->decision[0]==MARK17){', '''if(j->decision[0]==MARK19){
            /* check19 already checked the complete graph, artifact and evidence. */
        }else if(j->decision[0]==MARK17){'''),
        ('pool16.jobs[id]=draft16;', '''if(draft16.decision[0]==MARK19){
            if(check19(&draft16,&draft19))return STALE;
            pool16.graphs[id]=draft19;
        }else memset(pool16.graphs+id,0,sizeof(pool16.graphs[id]));
        pool16.jobs[id]=draft16;'''),
        ('REFLEX / 18', 'REFLEX / 19')
    ])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', type=Path, required=True)
    for k in ('source', 'include', 'asset', 'flag'):
        p.add_argument('--'+k, action='append', default=[])
    p.add_argument('--fixture', action='store_true')
    p.add_argument('--firmware-layout', action='store_true')
    a = p.parse_args()
    assets = list(a.asset)
    for version in (18, 19):
        weight = Path(os.environ[f'REFLEX_V{version}_STUDENT']).resolve(strict=True)
        if weight.read_bytes()[:4] != f'R{version}S'.encode():
            raise ValueError(f'incorrect student {version}')
        assets.append(f'student{version}={weight}')
    with patch.object(v17, 'prepare', prepare):
        image = v17.build(a.out_dir, a.source, [ROOT, previous.ROOT, *a.include],
                          assets, a.fixture, a.flag, a.firmware_layout)
        print(image.rename(image.with_name(image.name.replace('v17', 'v19'))))
