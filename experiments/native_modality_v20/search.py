"""Model-free search over opaque 8-field vectors. Calls evaluate only.

Evaluator contract (not implemented here): i32 arithmetic is checked.
Overflow must match the specified fault exactly. This module never runs it.
"""
import time
from collections import deque

from reflex.regions import ARITIES

def space():
    a, b, c, d, e, f, g, h = ARITIES
    return [(i, j, k, l, m, n, o, p)
            for i in range(a) for j in range(b) for k in range(c)
            for l in range(d) for m in range(e) for n in range(f)
            for o in range(g) for p in range(h)]

def prior(v):
    # Higher is simpler: 1.0 iff every field is the zero choice.
    return sum((a - 1 - x) / (a - 1) for x, a in zip(v, ARITIES)) / 8.0

def _ok(v):
    return len(v) == 8 and all(
        isinstance(x, int) and not isinstance(x, bool) and 0 <= x < a
        for x, a in zip(v, ARITIES))

class _Rng:
    def __init__(self, seed):
        self.s = int(seed) & 0xFFFFFFFF
    def nxt(self):
        self.s = (1664525 * self.s + 1013904223) & 0xFFFFFFFF
        return self.s
    def shuffle(self, xs):
        a = list(xs)
        i = len(a) - 1
        while i > 0:
            j = self.nxt() % (i + 1)
            a[i], a[j] = a[j], a[i]
            i -= 1
        return a

def pool(seed, size=512):
    """Goal-independent stratified pool: low-complexity prefix plus seeded strata."""
    sp = space()
    if size <= 0:
        return []
    size = min(int(size), len(sp))
    low_n = size // 2
    ordered = sorted(sp, key=lambda v: (sum(v), v))
    out = ordered[:low_n]
    seen = set(out)
    bands = {}
    for v in sp:
        bands.setdefault(sum(v), []).append(v)
    rng = _Rng(seed)
    keys = sorted(bands)
    shuf = {k: rng.shuffle(bands[k]) for k in keys}
    ptr = dict.fromkeys(keys, 0)
    while len(out) < size:
        moved = False
        for k in keys:
            i = ptr[k]
            if i < len(shuf[k]):
                ptr[k] = i + 1
                moved = True
                v = shuf[k][i]
                if v not in seen:
                    seen.add(v)
                    out.append(v)
                    if len(out) == size:
                        break
        if not moved:
            break
    return out

def micro_space():
    """Exhaustive micro-space: each field in {0, 1}. 256 legal vectors, lex."""
    return [(i, j, k, l, m, n, o, p)
            for i in range(2) for j in range(2) for k in range(2)
            for l in range(2) for m in range(2) for n in range(2)
            for o in range(2) for p in range(2)]

def _pc(obs):
    try:
        return int(obs.get("passcount", 0) or 0)
    except (TypeError, ValueError):
        return 0

def _neighbors(v):
    out = []
    for i, a in enumerate(ARITIES):
        for val in range(a):
            if val != v[i]:
                out.append(v[:i] + (val,) + v[i + 1:])
    return out

def run(candidates, scores, evaluate, feedback=False, budget=64, dynamic=False, wall=10.0):
    """Search up to budget. Never stops early because every example passed.

    Sound pruning: illegal vectors, duplicate candidates (first score kept),
    already-evaluated vectors, and, if not dynamic, anything outside the pool.
    Heuristic (order / expansion only): score rank, similarity rerank, which
    partials expand, neighbor rank, ranked restarts. Unevaluated pool members
    are not deleted by heuristics.
    """
    t0 = time.perf_counter()
    budget = max(0, int(budget))
    wall = max(0.0, float(wall))
    seen, score, src = set(), {}, []
    for i, raw in enumerate(candidates):
        if isinstance(raw, (str, bytes)):
            continue
        try:
            t = tuple(raw)
        except TypeError:
            continue
        if not _ok(t) or t in seen:
            continue
        seen.add(t)
        src.append(t)
        score[t] = float(scores[i]) if i < len(scores) else 0.0
    ranked = sorted(src, key=lambda v: (-score[v], -prior(v), v))
    admitted = set(ranked)
    proposed, expanded = len(ranked), 0
    attempts, done = [], {}
    ordering = iter(ranked)
    center = None
    cursor, step = 0, 0
    neigh, nset, grew = deque(), set(), set()

    def el():
        return time.perf_counter() - t0

    def best():
        if not done:
            return None
        return max(done, key=lambda u: (
            _pc(done[u]), 1 if done[u].get("valid") else 0, prior(u),
            tuple(-x for x in u)))

    def take_orig():
        nonlocal cursor
        while cursor < len(ranked):
            v = ranked[cursor]
            cursor += 1
            if v not in done:
                return v
        return None

    def take_nb():
        while neigh:
            v = neigh.popleft()
            nset.discard(v)
            if v not in done:
                return v
        return None

    def select():
        nonlocal step, center, ordering
        if not dynamic:
            # Stable bucket order preserves the prior ordering within a distance.
            bp = best() if feedback else None
            if bp is not None and _pc(done[bp]) > 0 and bp != center:
                center = bp
                buckets = [[] for _ in range(9)]
                for v in ranked:
                    if v not in done:
                        buckets[sum(x!=y for x,y in zip(v,bp))].append(v)
                ordering = (v for bucket in buckets for v in bucket)
            return next(ordering, None)
        step += 1
        # Ranked restart every 4th pick so neighbor exploitation cannot starve the pool.
        if step % 4 == 1 or not neigh:
            return take_orig() or take_nb()
        return take_nb() or take_orig()

    def expand(parent):
        nonlocal expanded, proposed
        if parent in grew:
            return
        grew.add(parent)
        bp = best()
        if _pc(done[parent]) < _pc(done[bp]):
            return  # heuristic: expand current best partials only
        nbs = _neighbors(parent)
        expanded += len(nbs)
        def nkey(w):
            if feedback:
                agr = sum(w[i] == bp[i] for i in range(8))
                return (-agr, -score.get(w,0.), -prior(w), w)
            return (-score.get(w,0.), -prior(w), w)
        fresh = sorted((w for w in nbs if w not in done and w not in nset), key=nkey)
        for w in reversed(fresh):
            if w not in admitted:
                admitted.add(w)
                proposed += 1
            neigh.appendleft(w)
            nset.add(w)

    while len(attempts) < budget and el() < wall:
        v = select()
        if v is None or el() >= wall:
            break
        obs = evaluate(v)
        if not isinstance(obs, dict):
            obs = {"passcount": 0, "total": 0, "signature": [], "valid": False}
        else:
            obs = dict(obs)
        done[v] = obs
        attempts.append({"v": list(v), "obs": obs, "seconds": el()})
        if dynamic:
            expand(v)
    work = (cursor < len(ranked) or bool(neigh)) if dynamic else len(done)<len(ranked)
    return {
        "attempts": attempts,
        "expanded": expanded,
        "proposed": proposed,
        "seconds": el(),
        "exhausted": not work,
    }

def micro_enumerate(evaluate, scores=None):
    """Exhaustive demo: evaluate every micro_space vector, score order, no pruning."""
    cands = micro_space()
    if scores is None:
        scores = [prior(v) for v in cands]
    return run(cands, scores, evaluate, feedback=False, dynamic=False,
               budget=len(cands), wall=1e9)
