"""Numerical, typed control regions on the checked six-word graph ABI."""
from .graph import _ROLES, _check, _copy, _words, inspect_graph

ARITIES = (3, 4, 5, 5, 3, 3, 4, 2)
LIMIT = 96


def _vector(v):
    fields = _words(v, len(ARITIES))
    _check(all(0 <= x < n for x, n in zip(fields, ARITIES)), "region choice")
    return fields


def _checked(rows):
    _check(len(rows) <= LIMIT, "region capacity")
    info = inspect_graph(rows)
    _check(not info['errors'], next(iter(info['errors']), "graph error"))
    _check(len(info['blocks']) == len(info['reachable']), "detached block")
    return rows


def _row(*args):
    return [*args, *([0] * (6 - len(args)))]


def build(v):
    """Expand a bounded region expression. All dependencies use local producers."""
    seed, stop, gate, term, join, carry, post, save = _vector(v)
    use_helper = post == 2 or (term == 3 and (post == 3 or (post == 0 and not gate)))
    rows = []

    def emit(*args):
        rows.append(_row(*args))

    def block(label, *kinds):
        emit(23, label)
        for i, kind in enumerate(kinds):
            emit(24, i, kind)

    def edge(side, args):
        for arg in args:
            emit(25, side, arg)

    def jump(label, args):
        edge(0, args)
        emit(14, label)

    def branch(pred, zero, nonzero):
        edge(0, zero[1])
        edge(1, nonzero[1])
        emit(15, pred, zero[0], nonzero[0])

    def finish(value):
        if save:
            emit(4, value)
        emit(13, value)

    # Live pointers in each loop region are [input, i, a, optional b].
    kinds = (1, 0, 0, 0) if carry else (1, 0, 0)
    live = (0, 1, 2, 3) if carry else (0, 1, 2)
    done = (5, live[2:])
    emit(22, 0, 1)
    block(0, 1)
    emit(5, 1, 0)
    if seed == 1:
        emit(3, 2)
    else:
        emit(5, 2, int(seed == 2))
    jump(1, (0, 1, 2, 1) if carry else live)

    block(1, *kinds)
    emit(2, 4, 0)
    emit(9, 5, 1, 4)
    branch(5, done, (2 if stop else 3 if gate else 4, live))

    if stop:
        block(2, *kinds)
        emit(18, 4, 0, 1)
        emit(3 if stop == 3 else 5, 5)
        emit(9 if stop == 2 else 10, 6, 4, 5)
        branch(6, (3 if gate else 4, live), done)

    if gate:
        block(3, *kinds)
        emit(18, 4, 0, 1)
        emit(3 if gate == 3 else 5, 5)
        if gate == 1:
            emit(9, 6, 5, 4)
        else:
            emit(9 if gate == 2 else 10, 6, 4, 5)
        emit(5, 7, 1)
        emit(6, 8, 1, 7)
        skip = (1, (0, 8, *live[2:]))
        accept = (4, live)
        if gate == 4:
            branch(6, accept, skip)
        else:
            branch(6, skip, accept)

    block(4, *kinds)
    emit(5, 4, 1)
    emit(6, 5, 1, 4)
    if term in (0, 3, 4):
        emit(18, 6, 0, 1)
    if term == 3:
        if use_helper:
            emit(12, 8, 1, 6)
        else:
            emit(8, 8, 6, 6)
    if term == 4:
        emit(3, 7)
        emit(7, 8, 6, 7)
    emit(6 + join, 9, 2, (6, 4, 1, 8, 8)[term])
    if carry:
        emit(6, 10, 3, 9 if carry == 1 else 4)
    jump(1, (0, 5, 9, 10) if carry else (0, 5, 9))

    block(5, *kinds[2:])
    if carry:
        emit(6, 2, 0, 1)
    r = 2 if carry else 0
    if post == 2:
        emit(12, 3, 1, r)
        finish(3)
    elif post == 3:
        emit(3, 3)
        emit(9, 4, r, 3)
        branch(4, (6, (r,)), (6, (3,)))
        block(6, 0)
        finish(0)
    elif post == 1:
        emit(5, 3, 0)
        emit(9, 4, r, 3)
        branch(4, (6, (r,)), (7, (r,)))
        block(6, 0)
        finish(0)
        block(7, 0)
        emit(5, 1, 0)
        emit(7, 2, 1, 0)
        finish(2)
    else:
        finish(r)
    if use_helper:
        emit(22, 1, 0)
        block(0, 0)
        emit(8, 1, 0, 0)
        emit(13, 1)
    return _checked(rows)


def edit(v, commands):
    """Atomically set region choices. Only the completed composition is lowered."""
    out = _vector(v)
    _check(isinstance(commands, (list, tuple)) and len(commands) <= LIMIT, "edit budget")
    for command in commands:
        field, value = _words(command, 2)
        _check(0 <= field < len(out) and 0 <= value < ARITIES[field], "choice")
        out[field] = value
    build(out)
    return out


def _payload(words):
    _check(len(words) % 6 == 0, "region width")
    return [words[j:j+6] for j in range(0, len(words), 6)]


def _definitions(prefix):
    kinds = {}
    for op, a, b, c, *_ in prefix:
        if _ROLES[op].startswith("D"):
            kinds[a] = (1 if op == 1 else kinds[b] if op == 11 else c if op == 16
                        else b if op == 24 else 0)
    return kinds


def _split(rows, i, label):
    """Split before i. Thread live pointers as ordered block arguments."""
    _checked(rows)
    _check(0 < i < len(rows) and rows[i][0] not in (22, 23, 24)
           and rows[i-1][0] != 25 and 1 <= label < 32, "split position")
    start = max(j for j in range(i) if rows[j][0] == 23)
    kinds = _definitions(rows[start+1:i])
    live = []
    for row in rows[i:]:
        if row[0] in (22, 23):
            break
        for role, value in zip(_ROLES[row[0]], row[1:]):
            if role in "VSR" and value in kinds and value not in live:
                live.append(value)
    rows[i:i] = [*(_row(25, 0, value) for value in live),
                 _row(14, label), _row(23, label),
                 *(_row(24, value, kinds[value]) for value in live)]


def _combine(rows, jump):
    """Inline a locally adjacent unconditional successor, renaming collisions."""
    _checked(rows)
    _check(0 <= jump < len(rows)-1 and rows[jump][0] == 14
           and rows[jump+1][:2] == [23, rows[jump][1]], "combine position")
    start = max(j for j in range(jump) if rows[j][0] == 23)
    cut = jump
    while rows[cut-1][0] == 25:
        cut -= 1
    args = [r[2] for r in rows[cut:jump]]
    source = _definitions(rows[start+1:cut])
    first = jump + 2 + len(args)
    bindings = dict(zip([r[1] for r in rows[jump+2:first]], args, strict=True))
    for row in rows[first:]:
        if row[0] in (22, 23):
            break
        roles = _ROLES[row[0]]
        for j, role in enumerate(roles, 1):
            if role in "VSR":
                row[j] = bindings[row[j]]
        if roles.startswith("D"):
            old = row[1]
            new = old if old not in source else next((i for i in range(32) if i not in source), None)
            _check(new is not None, "combined block handle pressure")
            row[1] = bindings[old] = new
            source[new] = None
    del rows[cut:first]
    # The final reachability and edge checks reject dangling predecessors.


def transaction(actions, commands, *, verify=None, checkpoint=None):
    """Prepare a fresh, checked graph. The caller owns publication and storage.

    Numerical formats are specified in experiments/native_modality_v20/REGIONS.md.
    The optional trusted verifier receives isolated copies of graph and lowering.
    Interruptions and rejection leave the caller's graph and its generations intact.
    """
    def stage(name):
        if checkpoint is not None:
            checkpoint(name)

    rows = _copy(actions)
    if rows:
        _checked(rows)
    _check(isinstance(commands, (list, tuple)) and len(commands) <= LIMIT, "edit budget")
    stage("construct")
    for record in commands:
        _check(isinstance(record, (list, tuple)) and 2 <= len(record) <= 3+LIMIT*6, "edit size")
        op, i, *words = _words(record, len(record))
        if op == 29:
            _check(len(words) == 2 and 0 <= i < len(rows)
                   and 1 <= rows[i][0] < len(_ROLES)
                   and 1 <= words[0] <= len(_ROLES[rows[i][0]]), "rebind")
            rows[i][words[0]] = words[1]
            stage("rebind")
        elif op == 30:
            _check(words and 0 <= i <= len(rows) and 0 <= words[0] <= len(rows)-i, "splice")
            rows[i:i+words[0]] = _payload(words[1:])
            stage("replace")
        elif op == 31 and len(words) == 1:
            _split(rows, i, words[0])
            stage("split")
        elif op == 32 and not words:
            _combine(rows, i)
            stage("combine")
        elif op == 33:
            entries = [j for j, row in enumerate(rows) if row[:2] == [22, i]]
            _check(len(entries) == 1, "function identity")
            start = entries[0] + 1
            end = next((j for j in range(start, len(rows)) if rows[j][0] == 22), len(rows))
            body = _payload(words)
            _check(all(row[0] != 22 for row in body), "nested function")
            rows[start:end] = body
            stage("function")
        else:
            raise ValueError("unknown structural edit")
        _check(len(rows) <= LIMIT, "region capacity")
    _checked(rows)
    stage("lower")
    if verify is not None:
        _check(verify(_copy(rows), inspect_graph(rows)["rows"]) is True, "verification failed")
    stage("verify")
    return rows
