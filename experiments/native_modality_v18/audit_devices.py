"""Replay stored numerical outputs only. No neural forward passes on Boat."""
from collections import Counter
import json
from pathlib import Path
import sys
from . import devices
from ..native_modality_v17 import devices as base


def audit(file):
    results = json.loads(file.read_bytes())
    assert results['ok'] and results['test_ids'] == base.TEST
    seen = set()
    correct = Counter()
    programs = set()
    for episode in results['episodes']:
        i, name = episode['id'], episode['method']
        assert i in range(base.N_EP) and name in devices.METHODS
        assert (name,i) not in seen
        seen.add((name,i))
        cfg = base.make_cfg(i)
        if name in ('neural_graph','interactive_graph'):
            assert not episode['used_reference_fallback'] and episode['stopped']
            symbolic = [tuple(row) for row in episode['program']]
            programs.add(tuple(symbolic))
            actions, bound = devices.nodes_to_actions(symbolic, base.observe(cfg))
            assert bound and [list(row) for row in actions] == episode['actions']
        verdict = base.audit(cfg, [tuple(row) for row in episode['actions']])
        for key in ('data_ok','effect_ok','effects','out','codes','obs'):
            assert episode[key] == verdict[key], (name,i,key)
        if i in base.TEST:
            correct[name] += verdict['effect_ok']
    assert len(seen)==base.N_EP*len(devices.METHODS)
    assert len(base.invalid_suite()) == 106
    assert len(base.recovery_suite()) == 4
    print(len(seen),'nominal replays',len(programs),'distinct predicted symbolic programs',dict(correct))


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
