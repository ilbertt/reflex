"""CPU pilot. Access calibration and training material only."""
from pathlib import Path
import sys
import tempfile

from . import search
from .execute import observe, choose, exact
from .trial import conduct
from .score import replay, aggregate
from .corpus import topology
from reflex.graph import lower
from reflex.regions import build
from ..native_modality_v19.record import engines
from ..native_modality_v19.judge import read, save


def pilot(calibration, training, out):
    out.mkdir()
    tasks = read(calibration)
    assert len(tasks)==8 and all(t['cohort']=='K' for t in tasks)
    public = [{k:r[k] for k in ('id','request','public')} for r in tasks]
    memory = read(training/'high.json')
    stats = {}
    with tempfile.TemporaryDirectory() as work:
        vm, traced, tape = engines(Path(work))
        for name in ('low','high','dev'):
            rows = read(training/(name+'.json'))
            for r in rows:
                assert exact(vm,lower(build(r['v'])),r['public']+r['hidden']), r['id']
        for arm in ('simple','random','feedback','frontier','retrieve','compose'):
            runs = conduct(arm,public,traced,tape,memory)
            save(out/(arm+'.json'),runs)
            results = [replay(vm,r,runs[r['id']],dict(flow=set(),dep=set())) for r in tasks]
            stats[arm] = aggregate(results)
            print(arm,stats[arm]['coverage'],stats[arm]['correct'],flush=True)
        micro = []
        for t in tasks:
            record = search.micro_enumerate(lambda v:observe(traced,tape,t['public'],v))
            attempts = record['attempts']
            assert len(attempts)==256
            signatures = {tuple(a['obs']['signature']) for a in attempts}
            survivors = [a for a in attempts if a['obs']['passcount']==6]
            wins = sum(exact(vm,lower(build(a['v'])),t['hidden']) for a in survivors)
            micro.append(dict(id=t['id'],probed=256,signatures=len(signatures),
                              survivors=len(survivors),correct=wins))
        stats['micro'] = micro
        stats['topologies'] = len({topology(build(v)) for v in search.micro_space()})
    save(out/'pilot.json',stats)


if __name__=='__main__':
    pilot(*map(Path,sys.argv[1:]))
