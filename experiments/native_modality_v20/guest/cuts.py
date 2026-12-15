"""Boat. Kill the fixture guest while a live structural edit is in progress."""
import gzip
import json
from pathlib import Path
import shutil
import sys

from ...native_modality_v14.machine.transport import Terminal
from ...native_modality_v14.study.guest import ok, one, select
from ...native_modality_v16.storage.crash import kill
from ...native_modality_v16.storage.disk import create, attach
from ...native_modality_v17.guest.demo import state
from ...native_modality_v18.retention import scan
from ...native_modality_v19.guest.demo import graph

START = '/seek20 0 0 0 0 3 5 0 -2 8 1 Sum the column.'
CHANGE = '/seek20 0 0 1 0 6 5 0 -2 9 1 Sum only values above zero.'


def interrupt(t, command, marker):
    t.process.stdin.write((command+'\n').encode())
    t.process.stdin.flush()
    for _ in range(600):
        line = t._line()
        if line == marker:
            kill(t)
            return
        assert not line.startswith('DONE '), line
    raise AssertionError('missing cut point')


def check(elf, out):
    out.mkdir(parents=True, exist_ok=False)
    initial = create(out/'initial.raw')
    disk = out/'trial.raw'
    table = [[3,1,1],[-1,2,0]]
    with attach(Terminal(elf,timeout=60), initial) as t:
        ok(t,'/pause')
        ok(t,'/table 0 1 1 4')
        for row in table:
            ok(t,'/row 0 '+' '.join(map(str,row)))
        ok(t,START)
        ok(t,'/admit 3')
        prior = graph(t)
        assert state(t)[0][6]==2
        ok(t,'/persist')
        ok(t,'/persist')
        kill(t)
    assert scan(initial)==[1,2]
    report = {}
    for kind, phases in [('transaction',range(1,7)),('checkpoint',range(1,6))]:
        for phase in phases:
            name = kind+str(phase)
            shutil.copyfile(initial,disk)
            with attach(Terminal(elf,timeout=60),disk) as t:
                assert graph(t)==prior
                if kind=='transaction' and phase<5:
                    ok(t,f'/fault20 {phase}')
                    interrupt(t,CHANGE,f'CUT20 {phase}')
                else:
                    response = ok(t,CHANGE)
                    assert one(response,'SPLICE20')[2]>0 and graph(t)==prior
                    if kind=='transaction' and phase==5:
                        ok(t,'/fault20 5')
                        interrupt(t,'/admit 6','CUT20 5')
                    else:
                        ok(t,'/admit 6')
                        after = graph(t)
                        assert after['info'][2]==2 and state(t)[0][6]==3
                        assert len(after['actions'])>len(prior['actions'])
                        if kind=='checkpoint':
                            interrupt(t,f'/cut {phase}',f'CUT16 {phase}')
                        else:
                            ok(t,'/persist')
                            ok(t,'/fault20 6')
                            interrupt(t,'/previous','CUT20 6')
                with gzip.open(out/(name+'.json.gz'),'wt') as f:
                    json.dump(t.transcript,f)
            valid = scan(disk)
            assert valid[:2]==[1,2]
            expected = ({3} if phase==6 else {2}) if kind=='transaction' else (
                {2} if phase<=3 else {3} if phase==5 else {2,3})
            assert valid[-1] in expected
            with attach(Terminal(elf,timeout=60),disk) as t:
                assert graph(t)==(prior if valid[-1]==2 else after)
                assert select(ok(t,'/export 0'),'ENTRY')==table
                ok(t,'/previous')
                assert graph(t)==prior
                ok(t,'/recover')
                assert graph(t)==(prior if valid[-1]==2 else after)
                ok(t,'/row 0 -5 3 1')
                ok(t,'/batch 1')
                job,sched = state(t)
                assert job[6]==(-3 if valid[-1]==2 else 3) and not sched[3]
                report[name] = dict(generations=valid, job=job)
                print(name,valid,flush=True)
    (out/'cuts.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    check(*map(Path,sys.argv[1:]))
