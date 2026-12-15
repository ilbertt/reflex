"""Add the V21 proposal command to an unchanged V20-compatible workspace."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

from ...native_modality_v20.guest import build as previous

ROOT = Path(__file__).parent.resolve()
v17 = previous.v17


def prepare(out, probe):
    previous.prepare(out, probe)
    previous.prior.derive(out/'kernel.inc', out/'kernel.inc', [
        ('#include "program20.inc"', '#include "program20.inc"\n#include "program21.inc"'),
        ('int native=command20(s);', 'int native=command21(s);if(native<0)native=command20(s);'),
        ("target16<0||!numbers(&q,v,1)||*q","target16<0||!approve21(&q,v)"),
        ('REFLEX / 20', 'REFLEX / 21')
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
    for version in (18, 19, 20, 21):
        weight = Path(os.environ[f'REFLEX_V{version}_STUDENT']).resolve(strict=True)
        if weight.read_bytes()[:4] != f'R{version}S'.encode():
            raise ValueError(f'incorrect student {version}')
        assets.append(f'student{version}={weight}')
    if a.fixture:
        a.flag.append('-DCUT20_FIXTURE')
    with patch.object(v17, 'prepare', prepare):
        image = v17.build(a.out_dir, a.source, [ROOT,previous.ROOT,previous.prior.ROOT,
                          previous.prior.previous.ROOT,*a.include],
                          assets, a.fixture, a.flag, a.firmware_layout)
        print(image.rename(image.with_name(image.name.replace('v17','v21'))))
