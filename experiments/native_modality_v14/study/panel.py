"""V14 reference functions. The guest receives prompts and its own requested observations only."""
from pathlib import Path
import random

LO, HI = -(1 << 31), (1 << 31) - 1
PRIMITIVES = {
    "sum": "Add the two input numbers.",
    "sub": "Subtract the second input from the first.",
    "product": "Multiply the two inputs.",
    "square": "Square the first input.",
}
PRIMARY = [
    ("surplus", "scalar", "Total the two readings, then deduct the 37 units we owe."),
    ("units", "scalar", "Remove 43 damaged items from count x before multiplying by unit price y."),
    ("backup", "conditional", "Show the backup reading x when y falls below 29. Otherwise show y itself."),
    ("redirect", "record", "Use the replacement field y only for a code x of 53. Keep all other x codes unchanged."),
    ("tally", "fold", "For every batch deduct 41 rejects from x, then add the net quantity to the accumulator."),
    ("reserve", "event", "Each time a bill arrives, add a fee of 31 to y and subtract that whole charge from the previous balance."),
    ("floor", "linked", "Take 47 away from the square of x. Use the existing square operation in slot zero."),
    ("area", "linked", "Add 59 to the area of a square of side y. Call the square operation in slot zero."),
]
# inner, outer, replacement for outer, final, transfer after the edit
SEQUENCES = {
    "parcel": ("sum", "product", "sub",
        "Add the two parcel weights and multiply their total by 23 for postage.",
        "Add both parcel weights, subtract 23, then add the difference to the running accumulator."),
    "mileage": ("sub", "sum", "product",
        "Take start y from finish x, then add 67 for the approach road.",
        "For each journey, take y from x, multiply the distance by 67 and add that to the last displayed total."),
    "stock": ("product", "sub", "sum",
        "Multiply units x by package count y and remove 73 reserved items from that quantity.",
        "Add units x times packages y plus a bonus of 73 to the accumulator, combining the bonus with the product first."),
    "quotas": ("sum", "sub", "product",
        "Take the combined usage of both channels away from a quota of 79.",
        "Charge 79 times the sum of both channel readings against the last balance, subtracting the whole charge at once."),
    "energy": ("sub", "product", "sub",
        "Subtract baseline y from reading x and scale that difference by 83.",
        "Take the difference x minus y away from 83. Deduct this remaining allowance from the accumulator."),
    "supply": ("product", "sum", "sub",
        "Increase the initial stock of 89 by the product of the two delivery fields.",
        "Find the shortage by subtracting x times y from 89. Deduct that shortage from the last display on every delivery."),
}


def cases():
    second = Path(__file__).with_name("second.txt").read_text().splitlines()
    result = {}
    for i, ((key, kind, prompt), numbered) in enumerate(zip(PRIMARY, second, strict=True), 1):
        prefix, other = numbered.split(". ", 1)
        assert prefix == str(i)
        assert other and other != prompt and other.isascii()
        for suffix, text in [("a", prompt), ("b", other)]:
            result[f"{i:02d}{suffix}"] = (key, kind, text)
    return result


def sequence(key):
    a, b, edit, prompt, transfer = SEQUENCES[key]
    return [
        ("inner", 0, a, PRIMITIVES[a]),
        ("outer", 1, b, PRIMITIVES[b]),
        ("final", 2, key, prompt),
        ("repeat", 2, key, prompt),
        ("edit", 1, edit, "/replace " + PRIMITIVES[edit]),
        ("transfer", 3, key + "-transfer", transfer),
    ]


def checked(n):
    if not LO <= n <= HI:
        raise OverflowError
    return n


def answer(key, x, y, acc, last):
    try:
        if key == "sum": return checked(x+y)
        if key == "sub": return checked(x-y)
        if key == "product": return checked(x*y)
        if key == "square": return checked(x*x)
        if key == "surplus": return checked(checked(x+y)-37)
        if key == "units": return checked(checked(x-43)*y)
        if key == "backup": return x if y < 29 else y
        if key == "redirect": return y if x == 53 else x
        if key == "tally": return checked(acc+checked(x-41))
        if key == "reserve": return checked(last-checked(y+31))
        if key == "floor": return checked(checked(x*x)-47)
        if key == "area": return checked(checked(y*y)+59)
        if key == "parcel": return checked(checked(x+y)*23)
        if key == "mileage": return checked(checked(x-y)+67)
        if key == "stock": return checked(checked(x*y)-73)
        if key == "quotas": return checked(79-checked(x+y))
        if key == "energy": return checked(83*checked(x-y))
        if key == "supply": return checked(89+checked(x*y))
        if key == "parcel-transfer": return checked(acc+checked(checked(x+y)-23))
        if key == "mileage-transfer": return checked(last+checked(checked(x-y)*67))
        if key == "stock-transfer": return checked(acc+checked(checked(x*y)+73))
        if key == "quotas-transfer": return checked(last-checked(79*checked(x+y)))
        if key == "energy-transfer": return checked(acc-checked(83-checked(x-y)))
        if key == "supply-transfer": return checked(last-checked(89-checked(x*y)))
    except OverflowError:
        return None
    raise KeyError(key)


def hidden(key):
    rng = random.Random("v14/independent/i32/" + key)
    points = []
    for i in range(120):
        x, y, a, last, nxt = [rng.randint(-110, 110) for _ in range(5)]
        points.append((x, y, a, last, i % 3, nxt))
    for n in (LO, LO+1, -46341, -46340, -1, 0, 1, 2, 46340, 46341, HI-1, HI):
        points.extend([(n,n,1,-1,0,0), (n,-1,n,1,1,3), (1,n,0,n,2,n),
                       (n,1,HI,LO,0,0), (-1,n,LO,HI,0,0), (n,0,HI,LO,0,0)])
    for k in (23,29,31,37,41,43,47,53,59,67,73,79,83,89):
        for v in (k-1, k, k+1):
            points.extend([(v, -7, 3, 5, 0, 0), (7, v, 3, 5, 0, 0)])
    series = [[(LO,1), (2,HI), (HI,-1), (0,0)], [(53,29), (3,3), (-1,-1), (1,0)]]
    series += [[(rng.randint(-96,96), rng.randint(-96,96)) for _ in range(8)] for _ in range(12)]
    return points, series


FOLDS = {"tally", "parcel-transfer", "stock-transfer", "energy-transfer"}
GUEST = [(0,0,0,0), (-2,7,-4,9), (3,-8,2,-1), (53,29,17,-2),
         (53,28,-7,42), (HI,1,LO,1), (LO,-1,HI,0), (46341,46341,1,3)]
