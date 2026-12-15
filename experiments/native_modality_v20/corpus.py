"""Boat data builder. No import of the sealed evaluation or guest panel."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

from reflex.regions import build
from reflex.graph import lower
from ..native_modality_v19.bench import canonical
from ..native_modality_v19.judge import read, save
from .oracle import oracle


def topology(rows):
    # Root-first numbering, including calls and the actual callee target.
    blocks = {}
    for op, a, b, c, *_ in rows:
        if op == 22:
            f = a
        if op == 23:
            section = blocks[f, a] = []
        if op in (12, 13, 14, 15):
            targets = {12: [(b, 0)], 13: [], 14: [(f, a)], 15: [(f, b), (f, c)]}
            section.append((op, targets[op]))
    todo = [(0, 0)]
    def number(target):
        if target not in todo:
            todo.append(target)
        return todo.index(target)
    return tuple(tuple((op, *(number(t) for t in dest)) for op, dest in blocks[k]) for k in todo)


def key(v):
    return hashlib.sha256(json.dumps(list(v), separators=(',', ':')).encode()).hexdigest()


def describe(v):
    a, stop, gate, term, join, side, post, save_result = v
    lines = ['Visit the readings in order. Start the accumulator at ' +
             ('zero.', 'the initial state.', 'one.')[a]]
    if stop:
        lines.append('Stop before the first ' + ('', 'zero.', 'negative.', 'value equal to state.')[stop])
    if gate:
        lines.append('Process only ' + ('', 'positive', 'negative', 'state-matching', 'nonzero')[gate] + ' entries.')
    lines.append(('Add to it ', 'Subtract from it ', 'Multiply it by ')[join] +
                 ('the value.', 'one.', 'the original zero-based index.', 'the squared value.',
                  'the value minus the initial state.')[term])
    if side:
        lines.append(('','Also sum the updated accumulators and add that sum at the end.',
                      'At the end add the count of processed entries.')[side])
    if post:
        lines.append(('', 'Take the absolute value.', 'Square the result.',
                      'Raise the result to the original state if lower.')[post])
    lines.append('Save and return the result.' if save_result else 'Return the result without changing state.')
    return ' '.join(lines)


def novelty(v):
    _, stop, gate, _, _, _, post, _ = v
    return bool((stop and gate) or (stop and post in (1, 3)) or (gate and post == 2))


def design(blocked):
    # Pair tasks on all fields except the assignment of post-processing to
    # pre-loop choices. Each cell has the same post histogram in every batch.
    rng = random.Random(20001)
    low, high = [], []
    used = set(blocked)
    for batch in range(16):
        for i, post in enumerate([2,2,0,0,0,0,1,1,1,3,3,3,2,2,1,3]):
            for _ in range(10000):
                stop = rng.randrange(1,4) if i < 4 else 0
                gate = rng.randrange(1,5) if 4 <= i < 12 else 0
                before = [rng.randrange(3), stop, gate, rng.randrange(5), rng.randrange(3), rng.randrange(3)]
                effect = rng.randrange(2)
                x = before + [(2,1,3,0)[i//4],effect]
                y = before + [post,effect]
                if key(x) not in used and key(y) not in used:
                    break
            else:
                raise RuntimeError('exhausted matched strata')
            low.append(x)
            high.append(y)
            used.update([key(x),key(y)])
    dev = []
    while len(dev) < 192:
        v = [rng.randrange(n) for n in (3,4,5,5,3,3,4,2)]
        if not novelty(v) and key(v) not in used:
            used.add(key(v))
            dev.append(v)
    return low, high, dev


def task(v, name):
    rng = random.Random('r20'+name)
    public = [([2,-3,4,0],5),([], -2),([3,6,0,-1],1),([-2,3,2,-1],2),([4,1,-1,0,5],4),([0,-3,1],-3)]
    hidden = [([-(2**31)], -1), ([2**31-1,1], 0), ([-1], -2**31), ([0], 2**31-1)]
    for _ in range(48):
        hidden.append(([rng.randrange(-7,8) for _ in range(rng.randrange(16))],rng.randrange(-6,7)))
    def label(cases):
        return [[xs,s,*oracle(v,xs,s)] for xs,s in cases]
    return dict(v=v,id=name,request=describe(v),public=label(public),hidden=label(hidden))


def profile(rows):
    graphs = [build(r['v']) for r in rows]
    lengths = [len(g) for g in graphs]
    return dict(tasks=len(rows),topologies=len({topology(g) for g in graphs}),
                dependencies=len({canonical(g) for g in graphs}),
                fields=[dict(Counter(col)) for col in zip(*(r['v'] for r in rows))],
                operations=dict(Counter(a[0] for g in graphs for a in g)),
                rows=[min(lengths),sum(lengths)/len(lengths),max(lengths)],
                max_lowered=max(len(lower(g)) for g in graphs),
                loop_depth=1,guarded=sum(bool(r['v'][2]) for r in rows),
                early=sum(bool(r['v'][1]) for r in rows),
                double_carry=sum(bool(r['v'][5]) for r in rows),
                calls=sum(any(a[0]==12 for a in g) for g in graphs),
                state_updates=sum(r['v'][7] for r in rows))


def generate(exclusions, out):
    out.mkdir()
    stats = {}
    for group, vectors in zip(('low','high','dev'),design(read(exclusions)),strict=True):
        assert not any(novelty(v) for v in vectors)
        rows = [task(v,group+str(i)) for i,v in enumerate(vectors)]
        save(out/(group+'.json'),rows)
        stats[group] = profile(rows)
        if group != 'dev':
            stats[group+'64'] = profile(rows[:64])
    for n in ('','64'):
        assert stats['low'+n]['fields'] == stats['high'+n]['fields']
        assert stats['low'+n]['topologies'] < stats['high'+n]['topologies']
    save(out/'design.json',stats)


if __name__ == '__main__':
    generate(*map(Path,sys.argv[1:]))
