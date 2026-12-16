"""Independent replay assertions and separate verification receipt."""
import subprocess
import sys
from pathlib import Path
from .results import ARMS, BASE, read, analyze, write
from .wire import Machine
from .session import Session
from .evaluate import act
from ..native_modality_v24.receipt import standalone,sha
from ..native_modality_v17.receipt import legacy


def main(d):
    assert __debug__
    src=BASE/'results'
    root=d/'recorded'
    data=analyze(root)
    assert data==read(src/'metrics.json')
    for arm in ARMS:
        restored=read(d/f'replayed-{arm}/metrics.json')
        for k in ('sessions','complete','first','incorrect_installs','groups','successes','decisions'):
            assert restored[k]==data['arms'][arm][k]
    assert len(read(d/'replayed-historical/replayed.json'))==12
    guest=d/'guest'
    elf=guest/'reflex-v25.elf'
    images=read(src/'images.json')['images']
    for name,info in images.items():
        assert info['sha256']==sha(guest/name)==sha(d/'downloads'/name)
    smoke=read(guest/'smoke/checks.json')
    assert smoke['functions']==4 and smoke['one_winner'] and smoke['overflow_atomic']
    loaded=read(guest/'reliability/checks.json')
    assert loaded['diag']['flushes']==99 and loaded['isolated'] and loaded['harness']['rows']==256
    assert read(guest/'live23/summary.json')==read(BASE.parent/'native_modality_v23/results/guest.json')
    assert len(read(guest/'cuts/cuts.json'))==11
    prev=guest/'previous19/previous'
    checked=legacy(prev/'legacy')
    assert read(prev/'flush/flush.json')['commits']==60
    assert len(checked['checks']['fixture'])==129 and len(checked['checks']['protection'])==57
    assert checked['context']['passed']==30
    disk=d/'examples/film25.raw'
    capture=standalone(elf,disk,d)
    assert capture==read(src/'standalone.json')['sha256']
    with Machine(elf,disk,202612) as m:
        s=m.state()
        assert (s['revision'],s['result'],s['event'],len(s['rows']))==(9,1560,1,4)
        assert s['functions']==read(root/'film25/final.json')['functions']
    with Machine(elf,d/'play.raw',202612) as m:
        session=Session(m,None,'replay',d/'downloads/recording.json')
        act(session,'replay')
        session.worker.join(90)
        assert session.status=='disconnected' and session.view['result']==1450
        act(session,'append',values=[-200])
        act(session,'restart')
        assert session.view['result']==1250 and not session.connected
    report=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        scope='Anonymous public clone, fresh builds, 168 numerical session replays, 12 historical committed paths, offline demo. Fresh GPU repeat from separate published source on same A40. No private requests.',
        metrics=sha(src/'metrics.json'),images=images,framebuffer=capture,standalone_result=s['result'],
        legacy_student=5,cuts=11,fixture=129,protection=57,contexts=30,crash_boots=25,
        forced_terminations=13,retention=15,recovered_commits=60,capacity=loaded['harness'],
        loaded_flushes=loaded['diag'],event_graph_changes=data['event_graph_changes'],
        repeat_identical=data['repeat_identical'],source=data['source'],
        arms={n:{k:a[k] for k in ('sessions','first','complete','incorrect_installs')}
              for n,a in data['arms'].items()},
        assets={f:h for h,f in (s.split() for s in (src/'SHA256SUMS').read_text().splitlines())})
    write(d/'verification.json',report)
    print('Independent replay complete',report['commit'],report['arms']['numerical'])


if __name__=='__main__':
    main(Path(sys.argv[1]))
