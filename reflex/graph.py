"""Reflex symbolic graph v1. The input and executable interfaces are numerical."""
from dataclasses import dataclass, field

# Operand roles. Only V, S, R consume a value. Edges consume via ARG.
# D defines a result, I literal, K type, F function, L label, E edge.
_ROLES = ("", "D", "DR", "D", "S", "DI", "DSS", "DSS", "DSS", "DSS",
          "DSS", "DV", "DFV", "S", "L", "SLL", "DSK", "R", "DRS",
          "RSS", "DSS", "DSS", "FK", "L", "DK", "EV")
_SLOTS = {"V": (0, 1, 2), "S": (0,), "R": (1, 2)}
_LIMIT = 512


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _words(row, n):
    _check(isinstance(row, (list, tuple)) and len(row) == n and
           all(type(x) is int and -(2**31) <= x < 2**31 for x in row),
           "expected signed i32 words")
    return list(row)


def _copy(actions):
    _check(isinstance(actions, (list, tuple)) and len(actions) <= _LIMIT,
           "expected at most 512 actions")
    return [_words(row, 6) for row in actions]


def edit(actions, command):
    """Apply one numerical edit to a copy. Only lower() admits a complete graph."""
    rows = _copy(actions)
    _check(isinstance(command, (list, tuple)) and len(command) >= 3, "edit")
    op, index, col = _words(command[:3], 3)
    _check(op in (26, 27, 28, 29) and 0 <= index < len(rows) + (op == 26),
           "edit position")
    data = _words(command[3:], {26: 6, 27: 6, 28: 0, 29: 1}[op])
    if op == 29:
        code = rows[index][0]
        _check(1 <= code <= 25 and 1 <= col <= len(_ROLES[code]), "binding field")
        rows[index][col] = data[0]
    else:
        _check(col == 0 and (op != 26 or len(rows) < _LIMIT), "edit capacity or field")
        rows[index:index + (op != 26)] = [data] if data else []
    return rows


@dataclass
class _Block:
    key: tuple
    params: list = field(default_factory=list)
    types: dict = field(default_factory=dict)
    body: list = field(default_factory=list)
    arguments: tuple = field(default_factory=lambda: ([], []))
    targets: list = field(default_factory=list)
    last: dict = field(default_factory=dict)
    closed: bool = False


def _parse(rows, info):
    funcs, blocks, calls = {}, {}, []
    current = block = None
    for i, row in enumerate(rows):
        op, a, b, c, _, _ = row
        _check(1 <= op <= 25, f"{i}: opcode")
        roles = _ROLES[op]
        _check(not any(row[len(roles)+1:]), f"{i}: padding")
        for j, role in enumerate(roles, 1):
            arg = row[j]
            if role in "DSRVFL" and not 0 <= arg < 32:
                info["open"].append([i, j])
                raise ValueError(f"{i}: handle")
            if role == "K":
                _check(arg in (0, 1, 2) and (op != 16 or arg != 0), f"{i}: type")
        if op == 22:
            _check(current is None or block is not None, f"{i}: empty function")
            _check(a not in funcs and (funcs or (a, b) == (0, 1)), f"{i}: function")
            current, block = a, None
            funcs[a] = b
        elif op == 23:
            _check(current is not None and (block is not None or a == 0),
                   f"{i}: first block must be 0")
            key = (current, a)
            _check(key not in blocks, f"{i}: duplicate block")
            blocks[key] = block = _Block(key)
            info["blocks"].append(list(key))
        else:
            _check(block is not None and not block.closed, f"{i}: expected a block")
            if any(block.arguments):
                _check(op in (14, 15, 25), f"{i}: argument without edge")
            for j, role in enumerate(roles, 1):
                if role not in _SLOTS:
                    continue
                choices = [v for v, kind in block.types.items() if kind in _SLOTS[role]]
                info["compatible"].append([i, j, choices])
                value = row[j]
                if value not in choices:
                    info["open"].append([i, j])
                    raise ValueError(f"{i}: missing or mistyped operand {j}")
                block.last[value] = len(block.body)
            if op == 24:
                _check(not block.body and len(block.params) < 15, f"{i}: parameter")
                block.params.append(a)
            elif op == 25:
                _check(a in (0, 1), f"{i}: edge index")
                block.arguments[a].append(b)
            else:
                block.body.append(row)
                if op == 12:
                    calls.append((block.key, b, block.types[c]))
                if op in (13, 14, 15):
                    block.closed = True
                    labels = [] if op == 13 else [a] if op == 14 else [b, c]
                    block.targets = [(current, label) for label in labels]
                    _check(op == 15 or not block.arguments[1], f"{i}: extra edge")
            if roles[0] == "D":
                _check(a not in block.types, f"{i}: duplicate definition")
                kind = (1 if op == 1 else block.types[b] if op == 11 else c if op == 16
                        else b if op == 24 else 0)
                block.types[a] = kind
                info["values"].append([*block.key, a, kind])

    if current is None or block is None:
        info["open"].append([len(rows), 22 if current is None else 23])
    adj = {k: list(v.targets) for k, v in blocks.items()}
    for key, callee, kind in calls:
        adj[key].append((callee, 0))
        if callee not in funcs:
            info["unresolved"].append([callee, 0])
        else:
            _check(funcs[callee] == kind, "argument type")
    for (f, label), block in blocks.items():
        if not block.closed:
            info["open"].append([f, label, 13, 14, 15])
        if label == 0:
            _check([block.types[v] for v in block.params] == [funcs[f]], "entry signature")
        for target, args in zip(block.targets, block.arguments):
            if target not in blocks:
                info["unresolved"].append(list(target))
                continue
            dst = blocks[target]
            _check([block.types[v] for v in args] == [dst.types[v] for v in dst.params],
                   f"{block.key}: edge signature")
    todo, seen = [(0, 0)], set()
    while todo:
        key = todo.pop()
        if key in adj and key not in seen:
            seen.add(key)
            todo.extend(adj[key])
    info["reachable"] = [list(k) for k in sorted(seen)]
    _check(not info["unresolved"], "unresolved targets")
    _check(not info["open"], "incomplete graph")
    return blocks


def _copies(block, regs, edge):
    # Simultaneous assignment. Destination i is parameter i of the next block.
    moves, pending = [], {}
    for i, value in enumerate(block.arguments[edge]):
        src = regs[value]
        if src != i:
            pending[i] = src
        elif block.types[value]:
            moves.append([11, i, i, 0])  # Validate even an identity reference transfer.
    while pending:
        for dst in pending:
            if dst not in pending.values():
                moves.append([11, dst, pending.pop(dst), 0])
                break
        else:
            # Only permutation cycles remain. Register 15 is never a parameter.
            src = next(iter(pending))
            moves.append([11, 15, src, 0])
            pending = {d: (15 if s == src else s) for d, s in pending.items()}
    return moves


def _emit(blocks):
    code, offsets, fixups = [], {}, []

    def address(col, target):
        fixups.append((len(code), col, target))
        return 0

    for key, block in blocks.items():
        offsets[key] = len(code)
        regs = {v: i for i, v in enumerate(block.params)}
        for pc, row in enumerate(block.body):
            op, a, b, c, _, _ = row
            if op in (14, 15):
                zero = _copies(block, regs, 0)
                if op == 15:
                    other = _copies(block, regs, 1)
                    code.append([15, regs[a], len(code) + 2 + len(other), 0])
                    code.extend(other)
                    code.append([14, address(1, block.targets[1]), 0, 0])
                code.extend(zero)
                code.append([14, address(1, block.targets[0]), 0, 0])
                continue
            inst = row[:4]
            roles = _ROLES[op]
            for j, role in enumerate(roles, 1):
                if role in _SLOTS:
                    inst[j] = regs[row[j]]
            if op == 12:
                inst[2] = address(2, (b, 0))
            if roles[0] == "D":
                # R16 reads operands before writing its destination, including CALL.
                busy = {r for v, r in regs.items() if block.last.get(v, -1) > pc}
                reg = next((r for r in range(16) if r not in busy), None)
                _check(reg is not None, "register pressure")
                regs[a] = inst[1] = reg
            code.append(inst)
    _check(len(code) <= 96, "R16 code size")
    for pc, col, key in fixups:
        code[pc][col] = offsets[key]
    return code


def inspect_graph(actions):
    """Observe a draft without calling or installing it. A bad prefix stops analysis."""
    info = dict(errors=[], open=[], blocks=[], values=[], compatible=[], unresolved=[],
                reachable=[], rows=[])
    try:
        info["rows"] = _emit(_parse(_copy(actions), info))
    except ValueError as exc:
        info["errors"].append(str(exc))
    return info


def lower(actions):
    """Return fully validated numerical R16 rows, or raise ValueError."""
    result = inspect_graph(actions)
    if result["errors"]:
        raise ValueError(result["errors"][0])
    return result["rows"]
