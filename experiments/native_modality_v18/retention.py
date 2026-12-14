"""Reproduce the loss window on published media, then require retention on G18."""
import argparse
import gzip
import json
import shutil
import struct
import zlib
from contextlib import contextmanager
from pathlib import Path
from ..native_modality_v16.storage.crash import attach, Terminal, ok, one, kill, check


def scan(path):
    data = path.read_bytes()
    gens = []
    for i, block in enumerate((1, 130, 259)):
        header = data[block*512:(block+1)*512]
        magic, slot, size, gen, crc = struct.unpack_from('<5I', header)
        if magic != 0x36584652 or slot != i or size != 57416 or not gen:
            continue
        if zlib.crc32(header[:508]) != struct.unpack_from('<I', header, 508)[0]:
            continue
        start = (block+1)*512
        if zlib.crc32(data[start:start+size]) == crc:
            gens.append(gen)
    return sorted(gens)


def run(elf, old, baseline, observation, out):
    out.mkdir(parents=True, exist_ok=False)
    test = out/'trial.raw'
    results = []

    @contextmanager
    def boot(image, name):
        with attach(Terminal(image, timeout=60), test) as t:
            try:
                yield t
            finally:
                with gzip.open(out/(name+'.json.gz'), 'wt') as f:
                    json.dump(t.transcript, f)

    assert scan(observation) == [2]
    for i in range(3):
        shutil.copyfile(observation, test)
        with boot(elf, f'original{i}') as t:
            assert check(t, 1) == 2
            assert one(t.request('/previous'), 'DONE')[0] != 0
            ok(t, '/recover')
            assert check(t, 1) == 2
    assert scan(baseline) == [1, 2]
    for version, image, rounds in [(17, old, 1), (18, elf, 3)]:
        for i in range(rounds):
            for phase in range(1, 6):
                label = f'v{version}-{i}-{phase}'
                shutil.copyfile(baseline, test)
                with boot(image, label) as t:
                    assert check(t, 1) == 2
                    ok(t, '/previous')
                    assert check(t, 0) == 2
                    t.process.stdin.write(f'/cut {phase}\n'.encode())
                    t.process.stdin.flush()
                    assert t._line() == f'CUT16 {phase}'
                    kill(t)
                gens = scan(test)
                assert 2 in gens
                if phase <= 3:
                    assert gens == ([2] if version == 17 else [1, 2])
                if phase == 5:
                    assert 3 in gens
                if version == 18:
                    assert 1 in gens
                with boot(image, label+'-cold') as t:
                    assert check(t, int(3 not in gens)) == max(gens)
                    prior = one(t.request('/previous'), 'DONE')[0]
                    if len(gens) > 1:
                        assert prior == 0
                        check(t, int(3 in gens))
                    else:
                        assert prior != 0
                    results.append(dict(version=version, repeat=i, phase=phase, valid=gens, prior_status=prior))
                print(label, gens, prior, flush=True)
    (out/'retention.json').write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('elf', 'old', 'baseline', 'observation', 'out'):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
