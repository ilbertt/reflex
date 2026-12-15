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
