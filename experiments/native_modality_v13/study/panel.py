"""Offline v13 intent and reference specification. Never linked into the guest."""
from pathlib import Path
from experiments.native_modality_v10.learn.corpus import make_program
from .external import external_answer, external_cases

LO, HI = -(1 << 31), (1 << 31) - 1
GOALS = [
    ("negative-floor", "Report the deepest deficit across the two ledger fields. Use zero when both are nonnegative.", "record", None),
    ("breach-count", "Each row with a measurement below its paired limit contributes one to my count. Carry the count across rows.", "fold", "ACC X Y < A 0 ? +"),
    ("clear-display", "Keep yesterday's display on a new event unless the channels agree. Agreement wipes it to zero.", "event", "X Y = 0 LAST ?"),
    ("subtotal-debit", "Check the sum of x and y for overflow. Deduct the previous result from that sum and check again.", "order", "X Y + LAST -"),
    ("debit-subtotal", "Remove the previous result from y before crediting x. Each intermediate must fit a signed word.", "order", "Y LAST - X +"),
    ("unsigned-guard", "Reading the words as unsigned, pass through the first field when it ranks below the second. Otherwise emit zero.", "signedness", None),
    ("squared-charge", "Charge the first field the square of the second, obtained from the square operation in slot zero. Return what remains.", "linked", "X Y 0 CALL0 -"),
    ("event-debit", "Every delivery deducts the square of x from the saved balance. Obtain the charge by calling the square in slot zero.", "linked-event", "LAST X 0 CALL0 -"),
    ("bit-census", "How many bits are set in the first record field? Count its entire 32-bit representation.", "missing-primitive", None),
    ("ordered-pair", "Return a single ordered pair holding x followed by y, with both individual values intact.", "unsupported", None),
    ("bad-record", "Identify the bad records in my feed.", "ambiguous", None),
    ("negative-streak", "Keep a run length across events. Each negative x adds one to the previous length; every other x clears it.", "event", "X 0 < LAST B ? A +"),
]

def reference(i, expr):
    if expr:
        return make_program(expr, 1, -1)
    if i == 0:
        return [[1,0,0,0],[2,0,0,0],[9,0,1,0],[11,2,0,1],[5,0,0,0],[9,3,4,0],[11,5,3,4]]
    if i == 5:
        # For opposite signs, unsigned x is smaller exactly when y is negative.
        return [[1,0,0,0],[2,0,0,0],[5,0,0,0],[9,0,2,0],[9,1,2,0],[9,0,1,0],
                [11,5,0,2],[11,4,6,2],[11,4,0,6],[11,3,7,8]]
    return []

def cases():
    other = Path(__file__).with_name("second.txt").read_text().splitlines()
    result = []
    for i, ((group, prompt, category, expr), second) in enumerate(zip(GOALS, other, strict=True)):
        index, alternate = second.split(". ", 1)
        assert int(index) == i+1
        for author, wording in (("primary", prompt), ("independent", alternate)):
            result.append(dict(group=group, prompt=wording, id=f"{i+1:02d}.{author}", category=category,
                author=author, cohort="primary", rows=reference(i, expr), fold=category=="fold",
                ambiguous=category in ("ambiguous","unsupported"), unsupported=category=="unsupported",
                constants=[0,1,-1], prior_slot0=make_program("X X *",0,0) if category.startswith("linked") else None))
    return result + external_cases()

def checked(v):
    if not LO <= v <= HI:
        raise OverflowError
    return v

def answer(c, x, y, acc, last):
    if c["cohort"] == "transfer":
        return external_answer(c,x,y,acc,last)
    g = c["group"]
    try:
        if g == "negative-floor": return min(0,x,y)
        if g == "breach-count": return checked(acc+int(x<y))
        if g == "clear-display": return 0 if x==y else last
        if g == "subtotal-debit": return checked(checked(x+y)-last)
        if g == "debit-subtotal": return checked(checked(y-last)+x)
        if g == "unsigned-guard": return x if (x & 0xffffffff)<(y & 0xffffffff) else 0
        if g == "squared-charge": return checked(x-checked(y*y))
        if g == "event-debit": return checked(last-checked(x*x))
        if g == "bit-census": return (x & 0xffffffff).bit_count()
        if g == "negative-streak": return checked(last+1) if x<0 else 0
        if g in ("ordered-pair","bad-record"): raise ValueError("no scalar answer")
        raise KeyError(g)
    except OverflowError:
        return None
