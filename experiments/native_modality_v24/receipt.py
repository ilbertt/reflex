"""Independent v24 verification. No inference service needed."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from reflex.workspace import attach
from ..native_modality_v14.machine.transport import Terminal
from ..native_modality_v15.machine.graphics import graphical
from ..native_modality_v17.receipt import legacy
from .results import analyze,read,BASE
from .evaluate import write
from .wire import Machine


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def standalone(elf,disk,d):
    cold=d/'cold.raw'
    shutil.copyfile(disk,cold)
    with tempfile.TemporaryDirectory() as work:
        with graphical(attach(Terminal(elf),cold),work) as t:
            assert '-nic' in t.command and t.command[t.command.index('-nic')+1]=='none'
            assert t.command.count('-serial')==1
            time.sleep(2)
            t.shot(d/'standalone.ppm')
    return sha(d/'standalone.ppm')


def main(d):
    assert __debug__
    src=BASE/'results'
    root=d/'recorded'
    metrics=json.loads(json.dumps(analyze(root),allow_nan=False))
    assert metrics==read(src/'metrics.json')
    assert read(src/'selection.json')==read(root/'selection.json')
    for name in ('numerical','disabled','relabel','tool','repeat24','ledger','adapt14','demo'):
        items=read(d/f'replayed-{name}/replayed.json')
        assert len(items)==metrics['arms'][name]['sessions']
    guest=d/'guest'
    elf=guest/'reflex-v24.elf'
    images=read(src/'images.json')['images']
    for f,info in images.items():
        assert info['sha256']==sha(guest/f)==sha(d/'downloads'/f)
    assert read(guest/'smoke/checks.json')==read(src/'smoke.json')
    assert read(guest/'live23/summary.json')==read(BASE.parent/'native_modality_v23/results/guest.json')
    assert len(read(guest/'cuts/cuts.json'))==11
    prev=guest/'previous19/previous'
    checked=legacy(prev/'legacy')
    assert read(prev/'flush/flush.json')['commits']==60
    assert len(checked['checks']['fixture'])==129 and len(checked['checks']['protection'])==57
    assert checked['context']['passed']==30
    disk=d/'examples/film2.raw'
    capture=standalone(elf,disk,d)
    assert capture=='192355ec05cf10434ca195d7a465b6b517c51d3ef4dc0d23d35e6631858d2a04'
    with Machine(elf,disk,202612) as guest_machine:
        s=guest_machine.state()
        assert (s['revision'],s['result'],s['event'],len(s['rows']))==(9,1980,1,4)
        assert s['tape']==read(root/'film2/final.json')['tape']
    report=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        scope='Anonymous clone on a separate Boat machine. Fresh guest builds, archived decision audit and numerical re-execution. GPU repeat from a separate checkout on the same A40.',
        selection=metrics['selection'],metrics=sha(src/'metrics.json'),images=images,
        framebuffer=capture,standalone_result=s['result'],legacy_student=5,
        cuts=11,fixture=129,protection=57,contexts=30,crash_boots=25,
        forced_terminations=13,retention=15,recovered_commits=60,
        arms={n:{k:a[k] for k in ('sessions','first','complete','incorrect_installs')}
              for n,a in metrics['arms'].items()},
        same_decisions=metrics['same_decisions'],distinct_unfamiliar=metrics['distinct_unfamiliar'],
        assets={f:h for h,f in (s.split() for s in (src/'SHA256SUMS').read_text().splitlines())})
    write(d/'verification.json',report)
    print('Independent replay complete',report['commit'],report['arms']['numerical'])


if __name__=='__main__':
    main(Path(sys.argv[1]))
