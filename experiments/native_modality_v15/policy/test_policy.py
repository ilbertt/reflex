"""Refit, compare every rank, smoke-test the baseline and all public entry points."""
import argparse
import ctypes as C
import itertools
import os
from pathlib import Path
import random
import string
import subprocess
import tempfile

from train import ROOT, ATOMS, fit, predict, encode


class Result(C.Structure):
    _fields_ = [("plans", (C.c_int*5)*36), ("scores", C.c_int*36),
                ("style", C.c_int), ("event", C.c_int)]

    def __iter__(self):
        return iter((tuple(a), b) for a, b in zip(self.plans, self.scores))


def build(tmp):
    c = tmp/"probe.c"
    c.write_text("""
#include "model.h"
struct result { int p[36][5], s[36], style, event; };
void probe(const char *s, int mode, struct result *r) {
    if (mode == 2) p15_both(s, r->p, r->s, &r->style, &r->event);
    else {
        p15_rank(s, mode, r->p, r->s);
        p15_view(s, &r->style, &r->event);
    }
}
""")
    so = tmp/"probe.so"
    subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-fPIC",
                    "-shared", "-I", ROOT, c, "-o", so], check=True)
    lib = C.CDLL(str(so))
    lib.probe.argtypes = [C.c_char_p, C.c_int, C.POINTER(Result)]
    lib.probe.restype = None

    def run(text, mode=2):
        result = Result()
        lib.probe(text.encode("ascii"), mode, C.byref(result))
        return result
    return run


def check(run, model):
    grammar = [(i, o, x, 1-x, g) for i, o, x, g in itertools.product(
               range(3), range(2), range(2), range(3))]
    atoms = [a for group in ATOMS for phrases in group for a in phrases.split("|")]
    rng = random.Random(51)
    noise = ["".join(rng.choices(string.printable, k=rng.randrange(1027))) for _ in range(64)]
    requests = atoms + noise + ["", "*"*1024, "Y - X "*180, "x"*1024+" minus"]
    for s in requests:
        r = run(s)
        assert bytes(r) == bytes(run(s, 1)), s
        lex = run(s, 0)
        assert set(tuple(p) for p in lex.plans) == set(grammar)
        assert list(lex.scores) == sorted(lex.scores, reverse=True)
        a, b, x, g, style, event = predict(model, s)
        expected = [(p, a[p[0]] + b[p[1]] + x[p[2]] + g[p[4]]) for p in grammar]
        assert list(r) == sorted(expected, key=lambda pair: -pair[1]), s
        assert r.style == style.index(max(style)) and r.event == event.index(max(event))
    print("C parity", len(requests), "requests", len(requests)*36, "ordered plans")
    for s, axis, label in [
        ("unit price", 0, 2), ("product", 0, 2), ("plus", 0, 0), ("net", 0, 1),
        ("deduct", 1, 1), ("debit", 1, 1), ("sum", 1, 0),
        ("first minus second", 2, 0), ("second minus first", 2, 1),
        ("y from x", 2, 0), ("x from y", 2, 1), ("marked", 4, 1),
        ("unmarked", 4, 2), ("nonzero", 4, 1), ("all", 4, 0)
    ]:
        r = run(s)
        assert r.plans[0][axis] == label, (s, axis, list(r.plans[0]))
        assert bytes(r) == bytes(run("ZQ9! " + s.upper() + " ???")), s
    for s, targets in [("bar manual", (1, 0)), ("history live", (2, 1)),
                       ("number automatic", (0, 1)), ("", (0, 1))]:
        r = run(s)
        assert (r.style, r.event) == targets, (s, r.style, r.event)
    assert run("multiply", 0).plans[0][0] == 2
    assert run("unflagged", 0).plans[0][4] == 2
    print("order, eligibility, event, presentation, lexical control and distractors OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect", action="store_true", help="print atomic fit misses")
    args = parser.parse_args()
    model = fit()
    assert encode(model) == (ROOT/"weights.h").read_bytes()
    if args.inspect:
        for i, group in enumerate(ATOMS):
            misses = [s for c, phrases in enumerate(group) for s in phrases.split("|")
                      if (v := predict(model, s)[i]).index(max(v)) != c]
            print(i, "misses", misses)
    with tempfile.TemporaryDirectory() as tmp:
        check(build(Path(tmp)), model)

