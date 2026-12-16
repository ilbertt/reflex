"""Independent scope checks for Reflex v25 function edits. No host evaluation."""

GRAPH = ('tape', 'program', 'lowering', 'modeCode', 'seed')
POLICY = ('visible', 'event', 'period', 'cmp', 'threshold', 'position', 'size')
POLICY_OPS = {14, 15, 18}
GRAPH_OPS = {12, 19, 23}
INVOKE_OPS = {7, 20}
TOUCH = POLICY_OPS | GRAPH_OPS | INVOKE_OPS | {22}
RUN = ('result', 'ticks', 'timerError', 'revision')


def _fns(state):
    return {f['id']: f for f in state.get('functions') or []}


def _tape(fn):
    return [list(node) for node in fn.get('tape') or []]


def _upstreams(fn):
    return [arg for op, arg in _tape(fn) if op == 23]


def _chain(fns, fid):
    seen, stack = [], [fid]
    while stack:
        cur = stack.pop()
        if cur in seen or cur not in fns:
            continue
        seen.append(cur)
        stack.extend(_upstreams(fns[cur]))
    return seen


def _eq(a, b, keys):
    return all(a.get(k) == b.get(k) for k in keys)


def _freeze(before, after, fid, allow):
    if not _eq(before[fid], after[fid], [k for k in before[fid] if k not in allow]):
        raise AssertionError(f'unrelated field changed on {fid}')


def _check_undo(before, after):
    found = _fns(after)
    if len(found) > 4 or any(not 10 <= i <= 99 for i in found):
        raise AssertionError('undo left an illegal function slot')
    if len(found) != len(after.get('functions') or []):
        raise AssertionError('duplicate function after undo')
    return True


def check_scope(before, after, actions):
    """Assert policy edits keep foreign functions, tapes, and lowerings stable."""
    if len(actions)!=1 or actions[0][0] not in (12,14,15,19,21,22,23):
        raise AssertionError('expected one scoped mutation')
    if not actions or any(not a or not isinstance(a[0], int) for a in actions):
        raise AssertionError('actions required')
    if any(a[0] == 21 for a in actions):
        if actions != [[21]]:
            raise AssertionError('undo must be the sole action')
        return _check_undo(before, after)
    old, new = _fns(before), _fns(after)
    if len(new) > 4 or any(not 10 <= i <= 99 for i in new):
        raise AssertionError('function slot or id')
    targets, related = set(), set()
    for act in actions:
        op = act[0]
        if op not in TOUCH:
            continue
        fid = act[1]
        targets.add(fid)
        if op in INVOKE_OPS:
            related.update(_chain(old, fid))
        else:
            related.add(fid)
    for fid, fn in old.items():
        if fid not in related:
            if new.get(fid) != fn:
                raise AssertionError(f'unrelated function {fid} changed')
    policy_only = all(a[0] not in GRAPH_OPS | INVOKE_OPS for a in actions)
    for act in actions:
        op, payload = act[0], act[1:]
        if op not in TOUCH:
            continue
        fid = payload[0]
        if op != 12 and fid not in old:
            raise AssertionError('missing function')
        if op == 22:
            if new.get(fid) != old[fid]:
                raise AssertionError('inspect modified a function')
            continue
        if fid not in new:
            raise AssertionError('function disappeared')
        if policy_only or op in POLICY_OPS:
            _freeze(old, new, fid, {'revision'} | (set(POLICY) if op in POLICY_OPS else set()))
            if _tape(old[fid]) != _tape(new[fid]) or old[fid]['lowering'] != new[fid]['lowering']:
                raise AssertionError('policy edit changed graph or lowering')
        if op in INVOKE_OPS:
            for dep in _chain(old, fid):
                if dep in new and dep in old:
                    _freeze(old, new, dep, set(RUN))
        if op == 14:
            prop = {1:'size', 2:'position', 3:'visible'}[payload[1]]
            if new[fid][prop] != payload[2]:
                raise AssertionError('visible preview mismatch')
            _freeze(old, new, fid, {prop, 'revision'})
        elif op == 15:
            if new[fid]['event'] != payload[1] or new[fid]['period'] != payload[2]:
                raise AssertionError('event preview mismatch')
            _freeze(old, new, fid, {'event', 'period', 'revision'})
        elif op == 12:
            if new[fid]['modeCode'] != payload[1] or new[fid]['seed'] != payload[2]:
                raise AssertionError('mode or seed preview mismatch')
            if fid in old and not _eq(old[fid], new[fid], POLICY):
                raise AssertionError('replace did not preserve policy')
        elif op == 19:
            expect = _tape(old[fid])
            expect[payload[1]] = [payload[2], payload[3]]
            if _tape(new[fid]) != expect:
                raise AssertionError('tape node preview mismatch')
            _freeze(old, new, fid, {'tape', 'program', 'lowering', 'revision', 'inputs', 'dependencies', 'result', 'red'})
        elif op == 23:
            expect = [[opn, payload[2] if opn in (1, 24) and arg == payload[1] else arg]
                      for opn, arg in _tape(old[fid])]
            if _tape(new[fid]) != expect:
                raise AssertionError('rebind preview mismatch')
            _freeze(old, new, fid, {'tape', 'program', 'lowering', 'revision', 'inputs', 'dependencies', 'result', 'red'})
    if set(new) - set(old) - targets:
        raise AssertionError('unexpected function created')
    return True


def scope_tests():
    def fn(i, **kw):
        row = dict(id=i, revision=1, result=0, tape=[[1, 100], [8, 1]], program=['field A', 'add 1'],
                   modeCode=1, seed=2, cmp=0, threshold=0, red=0, event=0, period=0, ticks=0,
                   timerError=0, position=0, size=1, visible=True, lowering=99)
        row.update(kw)
        return row
    def st(fs, **kw):
        base = dict(revision=1, tx=0, preview=False, functions=fs, lastCreated=0, lastInvoked=0,
                    lastModified=0, selected=[])
        base.update(kw)
        return base
    a, b = fn(10), fn(11, tape=[[2, 3]], lowering=5, program=['integer 3'])
    before = st([a, b])
    check_scope(before, st([fn(10, visible=False, revision=2), b], preview=True, tx=1), [[14, 10, 3, 0]])
    check_scope(before, st([fn(10, event=1, period=5), b], preview=True, tx=1), [[15, 10, 1, 5]])
    check_scope(before, st([fn(10, modeCode=4, seed=9, tape=[[20, 1]], lowering=4), b], preview=True, tx=1),
                [[12, 10, 4, 9]])
    check_scope(before, st([fn(10, tape=[[1, 100], [9, 4]], lowering=8), b], preview=True, tx=1),
                [[19, 10, 1, 9, 4]])
    check_scope(before, st([fn(10, tape=[[1, 200], [8, 1]], lowering=6), b], preview=True, tx=1),
                [[23, 10, 100, 200]])
    check_scope(before, before, [[22, 10]])
    check_scope(before, st([fn(10, tape=[[2, 1]], lowering=3, visible=False), b]), [[21]])
    for bad, act in ((st([fn(10, visible=False, lowering=7), b], preview=True, tx=1), [[14, 10, 3, 0]]),
                     (st([fn(10, event=1, period=5), fn(11, tape=[[2, 3]], lowering=5, red=1)], preview=True, tx=1),
                      [[15, 10, 1, 5]]),
                     (st([a, b]), [[14, 10, 3, 0], [21]])):
        try:
            check_scope(before, bad, act)
        except AssertionError:
            continue
        raise AssertionError('scope violation was admitted')
    return True
