"""Add the V23 direct command to an unchanged V22-compatible workspace."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

from ...native_modality_v22.guest import build as previous

ROOT = Path(__file__).parent.resolve()
v17 = previous.v17


def prepare(out, probe):
    previous.prepare(out, probe)
    previous.previous.previous.prior.derive(out/'kernel.inc', out/'kernel.inc', [
        ('#include "program22.inc"', '#include "program22.inc"\n#include "program23.inc"'),
        ('int native=command22(s);', 'int native=command23(s);if(native<0)native=command22(s);'),
        ('REFLEX / 22', 'REFLEX / 23')
    ])
    (out/'encode23.inc').write_text(encoder())


def encoder():
    source=(v17.ROOT/'guest/decoder.h').read_text()
    body=source[source.index('static int encode17('):source.index('static float dot17(')]
    return body.replace('encode17','encode23').replace('model17','model23')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', type=Path, required=True)
    for k in ('source', 'include', 'asset', 'flag'):
        p.add_argument('--'+k, action='append', default=[])
    p.add_argument('--fixture', action='store_true')
    p.add_argument('--firmware-layout', action='store_true')
    a = p.parse_args()
    assets = list(a.asset)
    for version in (18, 19, 20, 21, 22, 23):
        weight = Path(os.environ[f'REFLEX_V{version}_STUDENT']).resolve(strict=True)
        if weight.read_bytes()[:4] != f'R{version}S'.encode():
            raise ValueError(f'incorrect student {version}')
        assets.append(f'student{version}={weight}')
    if a.fixture:
        a.flag.append('-DCUT20_FIXTURE')
    with patch.object(v17, 'prepare', prepare):
        image = v17.build(a.out_dir, a.source, [a.out_dir,ROOT,previous.ROOT,previous.previous.ROOT,previous.previous.previous.ROOT,previous.previous.previous.prior.ROOT,
                          previous.previous.previous.prior.previous.ROOT,*a.include],
                          assets, a.fixture, a.flag, a.firmware_layout)
        print(image.rename(image.with_name(image.name.replace('v17','v23'))))
