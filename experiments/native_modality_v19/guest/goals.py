"""Frozen user examples and independent numerical witnesses for guest scoring."""
import json
from pathlib import Path
import random

from ...native_modality_v18.bench import block, branch, jump, simple, scan, func
from reflex.graph import lower


PANEL = json.loads(Path(__file__).with_name('panel.json').read_text())
CONTROL = [
    dict(goal='size', prompt='Report the number of records.', reply=4),
    dict(goal='save_size', prompt='Save and return the input length.', reply=4),
]
PROBES = [([2,-3,4,0],5), ([], -2), ([3,6,0,-1],1)]
# Supplied up front. These are the only externally supplied examples.
REPLIES = {
    'third': (2,5,0,-2,3,1), 'prefix': (1,5,0,-2,2,1),
    'choose': (2,5,7,-2,7,1), 'calls': (64,5,0,-2,64,1),
    'triple': (12,12,0,0,12,12), 'revise': (16,16,0,0,16,16),
    'size': (4,5,0,-2,4,1), 'save_size': (4,4,0,0,4,4)
}


def cases():
    rng = random.Random(190612)
    yield [], 0
    yield [], 2**31-1
    yield [-2**31], -2**31
    yield [2**31-1], 0
    yield [0,-1,1,-2**31,2**31-1], 4
    yield [3]*64, 64
    yield [1]*63 + [0], -11
    for length in range(65):
        yield [rng.randrange(-31,32) for i in range(length)], rng.randint(-7,66)


def reference(goal, xs, s):
    if goal == 'third':
        return sum(x%3 == 0 for x in xs), s
    if goal == 'prefix':
        return next((i for i,x in enumerate(xs) if x<=0),len(xs)),s
    if goal == 'choose':
        return (7 if len(xs)>s else 2),s
    if goal == 'calls':
        return (2*len(xs))**2,s
    if goal == 'size':
        return len(xs), s
    z = {'triple':3,'revise':4,'save_size':1}[goal]*len(xs)
    return z,z


def witnesses():
    # Offline only. Neither actions nor reference outputs enter guest inference.
    yield 'third',scan([(5,6,3),(21,7,4,6),(10,8,7,5),(6,9,2,8)],9)
    yield 'prefix',simple((5,1,0), *jump(1,0,1),
        *block(1,1,0), (2,2,0), (9,3,1,2), *branch(3,(3,1),(2,0,1)),
        *block(2,1,0), (18,2,0,1), (5,3,0), (9,4,3,2), (5,5,1), (6,6,1,5),
        *branch(4,(3,1),(1,0,6)), *block(3,0), (13,0))
    yield 'choose',simple((3,1), (2,2,0), (9,3,1,2), *branch(3,(1,),(2,)),
        *block(1), (5,0,2), (13,0), *block(2), (5,0,7), (13,0))
    yield 'calls',simple((2,1,0),(12,2,1,1),(12,3,2,2),(13,3),
        *func(1,0),(6,1,0,0),(13,1), *func(2,0),(8,1,0,0),(13,1))
    for goal,k in [('triple',3), ('revise',4)]:
        yield goal,simple((2,1,0), (5,2,k), (8,3,1,2), (4,3), (13,3))


def test_witnesses(run):
    records = {}
    for goal,program in witnesses():
        actions = [list(row)+[0]*(6-len(row)) for row in program]
        rows = lower(actions)
        assert tuple(u for x,s in PROBES for u in reference(goal,x,s))==REPLIES[goal]
        fuel = []
        for xs,s in [*PROBES,*cases()]:
            result = run(rows,xs,s)
            assert result[:4]==(0,*reference(goal,xs,s),xs)
            fuel.append(result[4])
        assert max(fuel)<=4096
        records[goal]=dict(actions=actions,rows=rows,peak=max(fuel),count=len(fuel))
    assert {p['goal'] for p in PANEL} == set(records)
    return records


if __name__ == '__main__':
    from ...native_modality_v17.corpus.build import engines
    import tempfile
    with tempfile.TemporaryDirectory() as work:
        print(json.dumps(test_witnesses(engines(Path(work))[0]),sort_keys=True))
