"""Inject the v20 resident compiler and readout into v19's verified build."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

from ...native_modality_v19 import build as prior

ROOT = Path(__file__).parent.resolve()
v17 = prior.v17


def prepare(out, probe):
    prior.prepare(out, probe)
    prior.derive(out/'kernel.inc', out/'kernel.inc', [
        ('#include "guest/program19.inc"',
         '#include "guest/program19.inc"\n#include "program20.inc"'),
        ('int native=command19(s);', 'int native=command20(s);if(native<0)native=command19(s);'),
        ('pool16.graphs[id]=draft19;', 'cut20(5); pool16.graphs[id]=draft19;'),
        ('jobs_init();memcpy(&pool16,p,sizeof(pool16));',
         'jobs_init();cut20(6);memcpy(&pool16,p,sizeof(pool16));'),
        ('REFLEX / 19', 'REFLEX / 20')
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
    for version in (18, 19, 20):
        weight = Path(os.environ[f'REFLEX_V{version}_STUDENT']).resolve(strict=True)
        if weight.read_bytes()[:4] != f'R{version}S'.encode():
            raise ValueError(f'incorrect student {version}')
        assets.append(f'student{version}={weight}')
    if a.fixture:
        a.flag.append('-DCUT20_FIXTURE')
    with patch.object(v17, 'prepare', prepare):
        image = v17.build(a.out_dir, a.source, [ROOT, prior.ROOT, prior.previous.ROOT, *a.include],
                          assets, a.fixture, a.flag, a.firmware_layout)
        print(image.rename(image.with_name(image.name.replace('v17', 'v20'))))
