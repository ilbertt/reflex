"""Frozen G18 experiments. Offline witnesses only, never imported by a decoder."""
import ast
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import tempfile

from experiments.native_modality_v16.study import score
from experiments.native_modality_v17.corpus.build import engines
from reflex.graph import lower

MIN, MAX = -(1 << 31), (1 << 31) - 1


def block(label, *types):
    return [(23, label)] + [(24, i, t) for i, t in enumerate(types)]


def func(fid=0, kind=1):
    return [(22, fid, kind), *block(0, kind)]


def jump(label, *values):
    return [*((25, 0, v) for v in values), (14, label)]


def branch(predicate, zero, nonzero):
    return [*((25, 0, v) for v in zero[1:]), *((25, 1, v) for v in nonzero[1:]),
            (15, predicate, zero[0], nonzero[0])]


def simple(*body):
    return [*func(), *body]


def scan(body, result, start=0, initial=(5, 2, 0), suffix=(), remember=False):
    # Header/body: input, index, accumulator. Body values 3..5 are step, x, zero.
    return simple((5, 1, start), initial, *jump(1, 0, 1, 2),
                  *block(1, 1, 0, 0), (2, 3, 0), (9, 4, 1, 3),
                  *branch(4, (3, 2), (2, 0, 1, 2)),
                  *block(2, 1, 0, 0), (5, 3, 1), (18, 4, 0, 1), (5, 5, 0),
                  *body, (6, 14, 1, 3), *jump(1, 0, 14, result),
                  *block(3, 0), *([(4, 0)] if remember else []), (13, 0), *suffix)


ABS = [*func(1, 0), (5, 1, 0), (9, 2, 0, 1), *branch(2, (1, 0), (2, 0)),
       *block(1, 0), (13, 0), *block(2, 0), (5, 1, 0), (7, 2, 1, 0), (13, 2)]
DOUBLE = [*func(1, 0), (6, 1, 0, 0), (13, 1)]


def training():
    # Earlier stock teachers, with only function/argument names normalized.
    for family, prompt, source, op, value in [
        ("credits", "Total only the positive entries in xs, counting repeats.",
         "sum(x for x in xs if x > 0)", [(9, 6, 5, 4), (8, 7, 6, 4)], 7),
        ("frost", "Count how many values in xs are negative.",
         "sum(1 for x in xs if x < 0)", [(9, 6, 4, 5)], 6),
        ("energy", "Sum the squares of all values in xs.",
         "sum(x**2 for x in xs)", [(8, 6, 4, 4)], 6),
    ]:
        yield family, prompt, f"result = {source}\nnew_state = s\nreturn result, new_state", scan(
            [*op, (6, 8, 2, value)], 8)

    # Independently acquired function definitions for a held-out composition.
    yield "absolute", "Return the magnitude of the saved number.", "return abs(s), s", simple(
        (3, 1), (12, 2, 1, 1), (13, 2), *ABS)
    yield "twice", "Double the state without changing it.", "return s+s, s", simple(
        (3, 1), (12, 2, 1, 1), (13, 2), *DOUBLE)
    yield "size", "Report the number of records.", "return len(xs), s", simple((2, 1, 0), (13, 1))
    yield "saved", "Return the current saved value.", "return s, s", simple((3, 1), (13, 1))
    yield "save_size", "Save and return the input length.", "return len(xs), len(xs)", simple(
        (2, 1, 0), (4, 1), (13, 1))
    for k in (1, 2, 3, 4, 5, 7, 9, 11):
        c = (5, 2, k)
        yield "shift", f"Subtract {k} from state and return it without saving.", f"return s-{k}, s", simple(
            (3, 1), c, (7, 3, 1, 2), (13, 3))
        yield "scale", f"Return the number of records times {k}.", f"return len(xs)*{k}, s", simple(
            (2, 1, 0), c, (8, 3, 1, 2), (13, 3))
        yield "reset", f"Replace the saved value with {k} and return it.", f"return {k}, {k}", simple(
            c, (4, 2), (13, 2))
        yield "cap", f"Return the lesser of state and {k}.", f"return min(s,{k}), s", simple(
            (3, 1), c, (9, 3, 1, 2), *branch(3, (1, 2), (2, 1)),
            *block(1, 0), (13, 0), *block(2, 0), (13, 0))
        yield "threshold", f"Return one if the length exceeds {k}, zero otherwise.", (
            f"return int(len(xs)>{k}), s"), simple((2, 1, 0), c, (9, 3, 2, 1), (13, 3))
        yield "add_each", f"Add {k} to every element in place and return the length.", (
            f"for i in range(len(xs)):\n    xs[i] = xs[i]+{k}\nreturn len(xs), s"), scan(
                [(5, 6, k), (6, 7, 4, 6), (19, 0, 1, 7), (6, 8, 2, 3)], 8)
        yield "weighted", f"Sum all elements multiplied individually by {k}.", (
            f"return sum(x*{k} for x in xs), s"), scan(
                [(5, 6, k), (8, 7, 4, 6), (6, 8, 2, 7)], 8)
        yield "count_above", f"Count readings strictly higher than {k}.", (
            f"return sum(1 for x in xs if x>{k}), s"), scan(
                [(5, 6, k), (9, 7, 6, 4), (6, 8, 2, 7)], 8)
        yield "boost", f"Increase state by {k}, saving and returning the new value.", (
            f"return s+{k}, s+{k}"), simple((3, 1), c, (6, 3, 1, 2), (4, 3), (13, 3))


def development():
    yield "gap", "Return length minus state.", "return len(xs)-s, s", simple(
        (2, 1, 0), (3, 2), (7, 3, 1, 2), (13, 3))
    yield "empty", "Report one for an empty list and zero otherwise.", (
        "return int(not xs), s"), simple((2, 1, 0), (5, 2, 0), (10, 3, 1, 2), (13, 3))
    yield "sum_indices", "Sum positions of negative entries, starting at position one.", (
        "return sum(i+1 for i in range(len(xs)) if xs[i]<0), s"), scan(
            [(9, 6, 4, 5), (6, 9, 1, 3), (8, 7, 9, 6), (6, 8, 2, 7)], 8)
    yield "last", "Return the last element, or state on empty input.", (
        "return xs[-1] if xs else s, s"), simple(
            (2, 1, 0), *branch(1, (1,), (2, 0, 1)), *block(1), (3, 0), (13, 0),
            *block(2, 1, 0), (5, 2, 1), (7, 3, 1, 2), (18, 4, 0, 3), (13, 4))

def heldout():
    yield "length_square_state", "Add the square of the list length to state without saving.", (
        "return len(xs)**2 + s, s"), simple((2, 1, 0), (8, 2, 1, 1), (3, 3), (6, 4, 2, 3), (13, 4))
    yield "bit_two", "Read bit two of the list length, numbering from zero. Return 0 or 1.", (
        "return (len(xs) >> 2) & 1, s"), simple(
            (2, 1, 0), (5, 2, 4), (20, 3, 1, 2), (5, 4, 2), (21, 5, 3, 4), (13, 5))
    yield "state_sign", "Return the sign of state as minus one, zero or one.", (
        "return (1 if s>0 else -1 if s<0 else 0), s"), simple(
            (3, 1), (5, 2, 0), (9, 3, 1, 2), *branch(3, (1, 1), (2,)),
            *block(1, 0), (5, 1, 0), (9, 2, 1, 0), (13, 2),
            *block(2), (5, 0, -1), (13, 0))
    yield "bounded_increment", "Save and return state plus one, saturating at 2147483647.", (
        "v = s if s == 2147483647 else s+1\nreturn v, v"), simple(
            (3, 1), (5, 2, MAX), (10, 3, 1, 2), *branch(3, (1, 1), (2, 1)),
            *block(1, 0), (5, 1, 1), (6, 2, 0, 1), *jump(2, 2), *block(2, 0), (4, 0), (13, 0))
    yield "count_zeros", "How many entries are exactly zero?", "return xs.count(0), s", scan(
        [(10, 6, 4, 5), (6, 7, 2, 6)], 7)
    yield "sum_negative", "Sum only negative entries, keeping their signs.", (
        "return sum(x for x in xs if x<0), s"), simple(
            (5, 1, 0), *jump(1, 0, 1, 1), *block(1, 1, 0, 0), (2, 3, 0), (9, 4, 1, 3),
            *branch(4, (4, 2), (2, 0, 1, 2)), *block(2, 1, 0, 0), (18, 3, 0, 1),
            (5, 4, 0), (9, 5, 3, 4), (5, 6, 1), (6, 7, 1, 6),
            *branch(5, (1, 0, 7, 2), (3, 0, 7, 2, 3)), *block(3, 1, 0, 0, 0),
            (6, 4, 2, 3), *jump(1, 0, 1, 4), *block(4, 0), (13, 0))
    yield "last_equal", "Return the last zero-based position equal to state or -1 if absent.", (
        "p = -1\nfor i in range(len(xs)):\n    if xs[i]==s:\n        p=i\nreturn p, s"), scan(
            [(3, 6), (10, 7, 4, 6), (7, 8, 1, 2), (8, 9, 8, 7), (6, 10, 2, 9)], 10,
            initial=(5, 2, -1))
    yield "first_positive", "Return the first positive element, or zero when none exists.", (
        "for x in xs:\n    if x>0:\n        return x, s\nreturn 0, s"), simple(
            (5, 1, 0), *jump(1, 0, 1), *block(1, 1, 0), (2, 2, 0), (9, 3, 1, 2),
            *branch(3, (2,), (3, 0, 1)), *block(2), (5, 0, 0), (13, 0),
            *block(3, 1, 0), (18, 2, 0, 1), (5, 3, 0), (9, 4, 3, 2), (5, 5, 1), (6, 6, 1, 5),
            *branch(4, (1, 0, 6), (4, 2)), *block(4, 0), (13, 0))
    yield "adjacent_rises", "Count adjacent increases whose higher reading exceeds state.", (
        "return sum(1 for i in range(1,len(xs)) if xs[i-1]<xs[i] and xs[i]>s), s"), scan(
            [(7, 6, 1, 3), (18, 7, 0, 6), (9, 8, 7, 4), (3, 9), (9, 10, 9, 4),
             (8, 11, 8, 10), (6, 12, 2, 11)], 12, start=1)
    yield "equal_pairs", "Count equal pairs of readings at distinct positions i < j.", (
        "return sum(1 for i in range(len(xs)) for j in range(i+1,len(xs)) if xs[i]==xs[j]), s"), simple(
            (5, 1, 0), *jump(1, 0, 1, 1),
            *block(1, 1, 0, 0), (2, 3, 0), (9, 4, 1, 3), (5, 5, 1), (6, 6, 1, 5),
            *branch(4, (4, 2), (2, 0, 1, 2, 6)),
            *block(2, 1, 0, 0, 0), (2, 4, 0), (9, 5, 3, 4), (5, 6, 1), (6, 7, 1, 6),
            *branch(5, (1, 0, 7, 2), (3, 0, 1, 2, 3)),
            *block(3, 1, 0, 0, 0), (18, 4, 0, 1), (18, 5, 0, 3), (10, 6, 4, 5),
            (6, 7, 2, 6), (5, 8, 1), (6, 9, 3, 8), *jump(2, 0, 1, 7, 9),
            *block(4, 0), (13, 0))
    yield "prefix_in_place", "Replace each item with its inclusive prefix sum in place. Return the total.", (
        "v = 0\nfor i in range(len(xs)):\n    v += xs[i]\n    xs[i] = v\nreturn v, s"), scan(
            [(6, 6, 2, 4), (19, 0, 1, 6)], 6)
    yield "swap_ends", "Swap first and last in place, doing nothing on empty input. Return length.", (
        "if xs:\n    xs[0], xs[-1] = xs[-1], xs[0]\nreturn len(xs), s"), simple(
            (2, 1, 0), *branch(1, (2, 1), (1, 0, 1)),
            *block(1, 1, 0), (5, 2, 1), (7, 3, 1, 2), (5, 4, 0),
            (18, 5, 0, 4), (18, 6, 0, 3), (19, 0, 3, 5), (19, 0, 4, 6), *jump(2, 1),
            *block(2, 0), (13, 0))
    yield "median_of_three", "For exactly three entries, return the median.", (
        "return sorted(xs)[1], s"), simple(
            (5, 1, 0), (5, 2, 1), (5, 3, 2), (18, 4, 0, 1), (18, 5, 0, 2), (18, 6, 0, 3),
            (9, 7, 4, 5), *branch(7, (1, 5, 4, 6), (1, 4, 5, 6)),
            *block(1, 0, 0, 0), (9, 3, 2, 0), *branch(3, (2, 1, 2), (3, 0)),
            *block(2, 0, 0), (9, 2, 0, 1), *branch(2, (3, 1), (3, 0)),
            *block(3, 0), (13, 0))
    yield "state_append_count", "Add the count of odd elements to state and save and return the new value.", (
        "v = s + sum(x%2 for x in xs)\nreturn v, v"), scan(
            [(5, 6, 2), (21, 7, 4, 6), (8, 8, 7, 7), (6, 9, 2, 8)], 9,
            initial=(3, 2), remember=True)
    yield "compose_abs_double", "Call magnitude then doubling on state. Return the result without saving.", (
        "return abs(s)*2, s"), simple((3, 1), (12, 2, 1, 1), (12, 3, 2, 2), (13, 3),
                                      *ABS, *func(2, 0), *DOUBLE[3:])
    yield "scratch_reverse_dot", "Using a temporary reverse copy, return the dot product of xs with its reversal.", (
        "r = xs[::-1]\nreturn sum(xs[i]*r[i] for i in range(len(xs))), s"), simple(
            (2, 1, 0), (16, 2, 1, 1), (5, 3, 0), *jump(1, 0, 2, 3),
            *block(1, 1, 1, 0), (2, 3, 0), (9, 4, 2, 3), (5, 5, 0),
            *branch(4, (3, 0, 1, 5, 5), (2, 0, 1, 2)),
            *block(2, 1, 1, 0), (2, 3, 0), (5, 4, 1), (6, 5, 2, 4), (7, 6, 3, 5),
            (18, 7, 0, 2), (19, 1, 6, 7), *jump(1, 0, 1, 5),
            *block(3, 1, 1, 0, 0), (2, 4, 0), (9, 5, 2, 4),
            *branch(5, (5, 1, 3), (4, 0, 1, 2, 3)),
            *block(4, 1, 1, 0, 0), (18, 4, 0, 2), (18, 5, 1, 2), (8, 6, 4, 5),
            (6, 7, 3, 6), (5, 8, 1), (6, 9, 2, 8), *jump(3, 0, 1, 9, 7),
            *block(5, 1, 0), (17, 0), (13, 1))

class TextMachine(score.Machine):
    """Bounded diagnostic interpreter. Never compile or eval model outputs."""
    def assign(self, target, value):
        if isinstance(target, ast.Subscript):
            seq = self.expr(target.value)
            score.need(type(seq) is list, "mutable")
            seq[score.integer(self.expr(target.slice))] = score.integer(value)
        else:
            super().assign(target, value)

    def binary(self, op, a, b):
        if isinstance(op, (ast.BitAnd, ast.BitOr, ast.BitXor, ast.RShift, ast.LShift)):
            a, b = score.integer(a), score.integer(b)
            if isinstance(op, (ast.RShift, ast.LShift)):
                score.need(0 <= b < 32, "shift")
            return score.integer({ast.BitAnd: int.__and__, ast.BitOr: int.__or__,
                                  ast.BitXor: int.__xor__, ast.RShift: int.__rshift__,
                                  ast.LShift: int.__lshift__}[type(op)](a, b))
        return super().binary(op, a, b)


def text_run(source, xs, s):
    try:
        score.need(isinstance(source, str) and len(source) <= 4096, "source")
        # Reuse the v16 contract parser. Keep the actual names in the body.
        code, count = re.subn(r"^(\s*(?:```(?:python|py)?\s*\n\s*)?)def\s+solve\s*\(\s*xs\s*,\s*s\s*\)\s*:",
                              r"\1def f(xs, state):", source, count=1, flags=re.I)
        score.need(count == 1, "signature")
        m = TextMachine(xs, s)
        m.env["s"] = m.env.pop("state")
        answer = m.block(score.parse(code))
        score.need(answer is not None, "return")
        return [0, *answer, m.xs]
    except score.Reject as exc:
        return [6 if str(exc) == "overflow" else -1, 0, s, list(xs)]
    except (ArithmeticError, IndexError, ValueError, TypeError, RecursionError):
        return [-1, 0, s, list(xs)]


def inputs(family):
    rng = random.Random("reflex18/" + family)
    triple = family == "median_of_three"
    public = [([0, 3, -1], 3), ([-3, 5, 2], -4), ([4, 4, 0], 0), ([8, 2, 1], 7)]
    if not triple:
        public[2:] = [([], 0), ([4, 4, 0, 7, 7], 7)]
    hidden = [([MIN, 0, MAX], MIN), ([MAX, MIN, MAX], MAX), ([4, 4, 4], 0)] if triple else [
        ([MIN], MIN), ([MAX], MAX), ([1], MAX), ([0], MIN), ([], MAX), ([-1], -1),
        ([0, 0, 0], 0), (list(range(64)), 3), ([-1] * 64, MAX-1), ([MAX, 1], 1)]
    while len(hidden) < 40:
        n = 3 if triple else rng.randint(0, 40)
        xs = [rng.choice([0, rng.randint(-20, 20), rng.randint(-8, 8)]) for _ in range(n)]
        pair = (xs, rng.choice(xs) if xs and rng.randrange(3) == 0 else rng.randint(-24, 24))
        if pair not in public and pair not in hidden:
            hidden.append(pair)
    return public, hidden


def dataset():
    pairs = []
    for split, tasks in (("train", training), ("dev", development), ("test", heldout)):
        for i, (family, request, body, program) in enumerate(tasks()):
            source = "def solve(xs, s):\n    " + body.replace("\n", "\n    ")
            actions = [list(row) + [0] * (6 - len(row)) for row in program]
            try:
                rows = lower(actions)
            except ValueError as exc:
                raise ValueError(f"{family}: {exc}") from exc
            public, hidden = [[[xs, s, *text_run(source, xs, s)] for xs, s in cases]
                              for cases in inputs(family)]
            pairs.append(dict(id=f"{split}.{family}.{i}", split=split, family=family,
                              request=request, actions=actions, rows=rows, source=source,
                              public=public, hidden=hidden,
                              teacher=f"v16-coder-{2*i}" if split == "train" and i < 3 else "authored"))
    return pairs


def audit(pairs):
    assert len({p["request"] for p in pairs}) == len({p["id"] for p in pairs}) == len(pairs)
    report = {}
    seen = set()
    for split, size in (("train", 80), ("dev", 4), ("test", 16)):
        part = [p for p in pairs if p["split"] == split]
        assert len(part) == size
        keys = {(p["family"], tuple(a[0] for a in p["actions"])) for p in part}
        families, signatures = [set(items) for items in zip(*keys)]
        assert not seen.intersection(families | signatures), (split, seen.intersection(families | signatures))
        seen.update(families | signatures)
        report[split] = dict(tasks=size, families=len(families), signatures=len(signatures),
                             cases=0, overflows=0, max_steps=0)
    with tempfile.TemporaryDirectory() as work:
        run, trace, _ = engines(Path(work))
        for p in pairs:
            section = report[p["split"]]
            all_cases = p["public"] + p["hidden"]
            assert len({(tuple(x), s) for x, s, *_ in all_cases}) == 44
            for x, s, *expected in all_cases:
                result = run(p["rows"], x, s)
                assert expected[0] in (0, 6) and list(result[:4]) == expected, (
                    p["id"], x, s, result, expected)
                assert trace(p["rows"], x, s) == result
                section["cases"] += 1
                section["overflows"] += expected[0] == 6
                section["max_steps"] = max(section["max_steps"], result[-1])
    return report


if __name__ == "__main__":
    data = dataset()
    summary = audit(data)
    blob = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_bytes(blob)
    print(json.dumps(dict(sha256=hashlib.sha256(blob).hexdigest(), splits=summary), indent=2))
