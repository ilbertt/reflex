"""Offline v15 references. Only answers to solicited probes may reach the guest."""
import json
from itertools import product
from pathlib import Path

HERE = Path(__file__).parent
GOALS = json.loads((HERE / "goals.json").read_text())
DEMO = json.loads((HERE / "demo.json").read_text())
PLANS = [[i, o, x, 1-x, g] for i, o, x, g in product(range(3), range(2), range(2), range(3))]


def apply(op, a, b):
    value = (a+b, a-b, a*b)[op]
    if not -(1 << 31) <= value < (1 << 31):
        raise OverflowError
    return value


def step(plan, row, acc=0):
    inner, outer, x, y, gate = plan
    if gate and bool(row[2]) != (gate == 1):
        return acc
    return apply(outer, acc, apply(inner, row[x], row[y]))


def fold(plan, table):
    acc = 0
    for row in table:
        acc = step(plan, row, acc)
    return acc


def signature(plan, tables):
    return [fold(plan, table) for table in tables]


def interventions(plan, goal):
    """Isolate a wiring fault by replacing only one component offline.

    This measures counterfactual opportunity, never machine success. Different
    directed graphs can agree on ordinary records yet differ at i32 overflow.
    """
    target = goal["plan"]
    tables = goal["tables"]
    expected = signature(target, tables)
    groups = {"objects": (0, 1), "binding": (2, 3), "gate": (4,),
              "objects_and_binding": (0, 1, 2, 3), "full": range(5)}
    if plan not in PLANS:
        raise ValueError(plan)
    return {name: signature([target[j] if j in indexes else v for j, v in enumerate(plan)], tables) == expected
            for name, indexes in groups.items()}


def validate():
    assert len({g["id"] for g in GOALS}) == len(GOALS) == 8
    assert len({p for g in GOALS for p in g["prompts"]}) == 16
    assert len({tuple(g["plan"]) for g in GOALS}) == 8
    for g in GOALS + [DEMO]:
        assert g["plan"] in PLANS
        assert all(p.isascii() and len(p) <= 160 for p in g["prompts"])
        a, b, c, d = g["tables"]
        assert b[:-1] == a and len(b) == len(c)
        assert sum(u != v for u, v in zip(b, c)) == 1
        assert all(len(row) == 3 for table in g["tables"] for row in table)
        # 36 raw graphs, 18 functions at ordinary magnitudes (commutative
        # inner swaps or reversing both subtraction and folding sign).
        assert len({tuple(signature(p, g["tables"])) for p in PLANS}) == 18, g["id"]
    for prefix in ("", "edit_"):
        assert signature(DEMO[prefix+"plan"], DEMO["tables"]) == DEMO[prefix+"expected"]
