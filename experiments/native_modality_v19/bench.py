"""Frozen G19 paired benchmark. Witnesses and private cases are offline only."""
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile

from experiments.native_modality_v16.study.oracle import PROGRAMS
from experiments.native_modality_v17.corpus import examples
from experiments.native_modality_v17.corpus.build import engines
from experiments.native_modality_v18 import bench as previous
from experiments.native_modality_v18.bench import (
    block, branch, func, jump, simple, scan, text_run, MIN, MAX,
)
from reflex.graph import lower, _ROLES


def pad(program):
    return [list(row) + [0]*(6-len(row)) for row in program]


def canonical(actions, coarse=False):
    """Rooted graph fingerprint for validated, reachable G18 programs.

    Label blocks and callees by first incoming reference, independent of layout.
    Local dependencies are numbered by first use from ordered observable sinks.
    Omit literal data and unused pure definitions. This is a conservative
    structure key, never an assertion of semantic equivalence.
    """
    parts = {}
    f = None
    for op, a, b, c, *_ in pad(actions):
        if op == 22:
            f = a
        elif op == 23:
            section = parts[f, a] = []
        else:
            section.append((op, a, b, c))
    todo = [(0, 0)]
    result = []
    for owner, label in todo:
        body = parts[owner, label]
        producers = {a: (op,b,c) for op,a,b,c in body if _ROLES[op].startswith("D")}
        params = [a for op,a,b,c in body if op == 24]
        effects, defs, handles = [], [], {}

        def target(pair):
            if pair not in todo:
                todo.append(pair)
            return todo.index(pair)

        def value(handle):
            if handle not in handles:
                op,b,c = producers[handle]
                if op == 24:
                    spec = (op, params.index(handle), b)
                else:
                    kind = 6 if coarse and op in (6,7,8,9,10,20,21) else op
                    spec = (kind, *fields(op, (b,c), 1))
                handles[handle] = len(defs)
                defs.append(spec)
            return handles[handle]

        def fields(op, words, offset=0):
            for role, word in zip(_ROLES[op][offset:], words):
                if role in "VSR":
                    yield value(word)
                elif role == "L":
                    yield target((owner,word))
                elif role == "F":
                    yield target((word,0))
                else:
                    yield 0 if role == "I" else word

        for op,a,b,c in body:
            if not _ROLES[op].startswith("D"):
                effects.append((op,*fields(op,(a,b,c))))
            elif op == 12:
                effects.append((12,value(a)))  # Calls may have effects.
        result.append((tuple(producers[p][1] for p in params), tuple(defs), tuple(effects)))
    return tuple(result)


def equivalent(program):
    """Actual handle permutation and non-entry block reordering for cohort B."""
    result = []
    groups = []
    for op,a,b,c,_,_ in pad(program):
        if op == 22:
            groups = []
            result.append((22, 32-a if a else 0, b))
            continue
        if op == 23:
            group = []
            groups.append(group)
        row = [op]
        for role, x in zip(_ROLES[op], (a,b,c)):
            if role in "DVSR":
                x = 31-x
            elif role in "LF" and x:
                x = 32-x
            row.append(x)
        group.append(tuple(row))
    assert sum(r[0]==22 for r in program)==1
    for group in [groups[0], *reversed(groups[1:])]:
        if len(group) >= 4 and group[1][0]==24 and group[2][0]==group[3][0]==5:
            group[2], group[3] = group[3], group[2]
        result.extend(group)
    return result


# Each entry supplies independent arithmetic source and a numerical producer DAG.
# Scan body ids: 1 is i, 2 the carried scalar, 3 one, 4 x, 5 zero.
MAPS = [
    ("square", "the square of the reading", "x*x", [(8,6,4,4)]),
    ("rank", "the reading times its one-based position", "x*(i+1)", [(6,6,1,3),(8,7,4,6)]),
    ("lead", "the reading minus its zero-based index", "x-i", [(7,6,4,1)]),
    ("lag", "the index minus the reading", "i-x", [(7,6,1,4)]),
    ("rise", "the reading plus its zero-based index", "x+i", [(6,6,4,1)]),
    ("above", "one if the reading exceeds its zero-based index and zero otherwise",
     "int(i<x)", [(9,6,1,4)]),
    ("offset", "the reading minus the saved number", "x-s", [(3,6),(7,7,4,6)]),
    ("priced", "the reading times the saved number", "x*s", [(3,6),(8,7,4,6)]),
    ("index2", "the reading plus the square of its zero-based index", "x+i*i", [(8,6,1,1),(6,7,4,6)]),
    ("times", "the reading times its zero-based index", "x*i", [(8,6,4,1)]),
    ("reverse", "the reading times its one-based distance from the end",
     "x*(len(xs)-i)", [(2,6,0),(7,7,6,1),(8,8,4,7)]),
    ("bias", "the reading plus the list length", "x+len(xs)", [(2,6,0),(6,7,4,6)]),
    ("mid", "the reading times itself plus the index", "x*x+i", [(8,6,4,4),(6,7,6,1)]),
    ("short", "one if the reading is below the saved number and zero otherwise",
     "int(x<s)", [(3,6),(9,7,4,6)]),
    ("step", "the reading times the square of its one-based position",
     "x*((i+1)*(i+1))", [(6,6,1,3),(8,7,6,6),(8,8,4,7)]),
    ("width", "the reading times the list length", "x*len(xs)", [(2,6,0),(8,7,4,6)]),
    ("ramp", "the reading plus its one-based position", "x+(i+1)", [(6,6,1,3),(6,7,4,6)]),
    ("excess", "the reading minus the list length", "x-len(xs)", [(2,6,0),(7,7,4,6)]),
    ("place", "the reading minus its one-based distance from the end",
     "x-(len(xs)-i)", [(2,6,0),(7,7,6,1),(7,8,4,7)]),
    ("slope", "the squared difference between the reading and the saved number",
     "(x-s)*(x-s)", [(3,6),(7,7,4,6),(8,8,7,7)]),
    ("tilt", "the reading times its zero-based index, then add one",
     "x*i+1", [(8,6,4,1),(6,7,6,3)]),
    ("match", "one if the reading equals its one-based position and zero otherwise",
     "int(x==i+1)", [(6,6,1,3),(10,7,4,6)]),
    ("length2", "the reading plus the square of the list length",
     "x+len(xs)*len(xs)", [(2,6,0),(8,7,6,6),(6,8,4,7)]),
    ("residual", "the squared difference between the reading and the list length",
     "(x-len(xs))**2", [(2,6,0),(7,7,4,6),(8,8,7,7)]),
    ("profile", "the product of the saved number and the one-based index plus the reading",
     "s*(i+1)+x", [(3,6),(6,7,1,3),(8,8,6,7),(6,9,8,4)]),
    ("curve", "the square of the reading plus the square of its zero-based index",
     "x*x+i*i", [(8,6,4,4),(8,7,1,1),(6,8,6,7)]),
    ("strain", "the reading minus the square of the saved number",
     "x-s*s", [(3,6),(8,7,6,6),(7,8,4,7)]),
    ("season", "the reading plus the product of its index and the saved number",
     "x+i*s", [(3,6),(8,7,1,6),(6,8,4,7)]),
]
FOLDS = [
    ("sum", "Sum the scores.", "a += y", [(6,12,2,-1)]),
    ("balance", "Starting with state, subtract successive scores and save the result.",
     "a -= y", [(7,12,2,-1)]),
    ("replace", "Replace each reading with its score and return the total.",
     "xs[i] = y\n    a += y", [(19,0,1,-1),(6,12,2,-1)]),
    ("prefix", "Overwrite each reading with the running score total. Return the final total.",
     "a += y\n    xs[i] = a", [(6,12,2,-1),(19,0,1,12)]),
    ("ranked", "Multiply each score by its zero-based index and return the sum.",
     "a += y*i", [(8,10,-1,1),(6,12,2,10)]),
    ("matches", "Count scores equal to the original state. Save the count.",
     "a += int(y==s)", [(3,10),(10,11,-1,10),(6,12,2,11)]),
    ("gated", "Sum scores at positions where the original reading is positive.",
     "a += y*int(0<x)", [(9,10,5,4),(8,11,-1,10),(6,12,2,11)]),
    ("running", "Double the running total before adding each score, starting at zero.",
     "a = a*2+y", [(6,10,2,2),(6,12,10,-1)]),
    ("flag", "Replace each reading with one if its score exceeds state, else zero. Return the number of ones.",
     "xs[i] = int(s<y)\n    a += xs[i]", [(3,10),(9,11,10,-1),(19,0,1,11),(6,12,2,11)]),
    ("product", "Multiply the scores in order. Return one for no scores.",
     "a *= y", [(8,12,2,-1)]),
]


def transform(mapping, fold):
    key, label, expr, ops = mapping
    policy, summary, action, effect = fold
    store = policy in ("balance","matches")
    init = "s" if policy=="balance" else "1" if policy=="product" else "0"
    code = (f"a = {init}\nfor i in range(len(xs)):\n    x = xs[i]\n    y = {expr}\n"
            f"    {action}\nreturn a, " + ("a" if store else "s"))
    body = [*ops, *(tuple(ops[-1][1] if x==-1 else x for x in row) for row in effect)]
    return (key+"_"+policy, f"Score every item in order using {label}. {summary}", code,
            scan(body,12,initial=(3,2) if init=="s" else (5,2,int(init)),remember=store))


CALLS = [
    ("square", "square", "v*v", [(8,1,0,0)]),
    ("negate", "negate", "0-v", [(5,1,0),(7,2,1,0)]),
    ("increase", "add one to", "v+1", [(5,1,1),(6,2,0,1)]),
    ("is_zero", "test for zero in", "int(v==0)", [(5,1,0),(10,2,0,1)]),
]


def subroutine(k, fid=1):
    ops = CALLS[k][-1]
    return [*func(fid,0), *ops, (13,ops[-1][1])]


def anchors():
    # Keep historical requests verbatim in the familiar training bank.
    yield from list(previous.training())[:8]
    yield from list(previous.training())[17:25]
    for i, (name,label,code,_) in enumerate(CALLS):
        yield ("call_"+name, f"Use a function to {label} state and return the result.",
               f"v = s\nreturn {code}, s", simple((3,1),(12,2,1,1),(13,2),*subroutine(i)))


def training():
    fixed = list(anchors())
    yield from fixed
    seen = {canonical(p,True) for *_,p in fixed}
    # Interleave reducers to vary both dependencies and effects at each scale.
    for j in range(len(FOLDS)):
        for i, mapping in enumerate(MAPS):
            row = transform(mapping, FOLDS[(i+j)%len(FOLDS)])
            key = canonical(row[-1], True)
            if key not in seen:
                yield row
                seen.add(key)


def familiar():
    bank = list(anchors())
    paraphrases = [
        "What total do the strictly positive readings contribute?",
        "Give me the number of readings below zero.",
        "Add together all readings after squaring each.",
        "Ignore the batch and report the absolute value of memory.",
        "What is the stored number added to itself?",
        "Tell me how long this collection is.",
        "Read back my counter without touching it.",
        "Set my counter to the batch size and report the same value.",
        "Read state less two without changing it.",
        "Multiply the batch size by two and report it.",
        "Set my counter to two and report it.",
        "Return the smaller of two and memory.",
        "Indicate with one or zero whether the batch contains at least three records.",
        "Increment every element of this list by two and return its size.",
        "Add up all the entries after multiplying each by two.",
        "How many readings are greater than two?",
    ]
    for i, prompt in enumerate(paraphrases):
        name, _, body, program = bank[i]
        if i >= 8:
            program = equivalent(program)
        yield "A" if i<8 else "B", (name,prompt,body,program)


def nested():
    # Each ordered-by-position pair contributes an indicator. Only comparisons
    # and counts are used, so even signed extrema cannot overflow.
    variants = [
        ("lift", "the left value is below state and the right value is larger than the left",
         "a<s and a<b", [(9,7,4,6),(9,8,4,5)]),
        ("cross", "the left value exceeds state and the right value is below state",
         "a>s and b<s", [(9,7,6,4),(9,8,5,6)]),
        ("tie", "both values equal state", "a==s and b==s", [(10,7,4,6),(10,8,5,6)]),
        ("echo", "the right value equals state and the left value is smaller",
         "b==s and a<b", [(10,7,5,6),(9,8,4,5)]),
    ]
    for name, rule, condition, ops in variants:
        body = ("v = 0\nfor i in range(len(xs)):\n    a = xs[i]\n"
                "    for j in range(i+1,len(xs)):\n        b = xs[j]\n"
                f"        v += int({condition})\nreturn v, s")
        yield "pair_"+name, "Count pairs at positions i < j where "+rule+".", body, simple(
            (5,1,0), *jump(1,0,1,1),
            *block(1,1,0,0), (2,3,0),(9,4,1,3),(5,5,1),(6,6,1,5),
            *branch(4,(4,2),(2,0,1,2,6)),
            *block(2,1,0,0,0), (2,4,0),(9,5,3,4),(5,6,1),(6,7,1,6),
            *branch(5,(1,0,7,2),(3,0,1,2,3)),
            *block(3,1,0,0,0), (18,4,0,1),(18,5,0,3),(3,6),*ops,
            (8,9,7,8),(6,10,2,9),(5,11,1),(6,12,3,11),*jump(2,0,1,10,12),
            *block(4,0), (13,0))


def early():
    for name, rule, pred, cmp, term, inc, score in [
        ("equal", "equal to state", "x==s", (10,5,3,4), "sum", (6,7,2,3), "v+x"),
        ("low", "below state", "x<s", (9,5,3,4), "sum of squares", (8,6,3,3), "v+x*x"),
        ("high", "above state", "s<x", (9,5,4,3), "sum of zero-based positions", (6,7,2,1), "v+i"),
        ("at", "equal to its zero-based position", "x==i", (10,5,3,1), "signed sum subtracted from zero, term by term", (7,7,2,3), "v-x"),
    ]:
        body = ("v = 0\nfor i in range(len(xs)):\n    x = xs[i]\n"
                f"    if {pred}:\n        return v, s\n    v = {score}\nreturn v, s")
        extra = [(6,7,2,6)] if name=="low" else []
        yield "early_"+name, ("Stop just before the first item "+rule+
            ". Return the prefix's "+term+" or process all items if no match."), body, simple(
            (5,1,0),*jump(1,0,1,1),*block(1,1,0,0),(2,3,0),(9,4,1,3),
            *branch(4,(4,2),(2,0,1,2)),*block(2,1,0,0),(18,3,0,1),(3,4),cmp,
            *branch(5,(3,0,1,2,3),(4,2)),*block(3,1,0,0,0),inc,*extra,
            (5,8,1),(6,9,1,8),*jump(1,0,9,7),*block(4,0),(13,0))


def joins():
    for name, rule, pred, cmp, hot, cold, op1, op0 in [
        ("debit","length is below state","n<s",(9,3,1,2),"s-n","s+n",(7,2,1,0),(6,2,1,0)),
        ("zero","the list is empty","n==0",(10,3,1,4),"s*s","n-s",(8,2,1,1),(7,2,0,1)),
        ("match","length equals state","n==s",(10,3,1,2),"n+n","s*n",(6,2,0,0),(8,2,1,0)),
        ("short","state is below length","s<n",(9,3,2,1),"s+n","n*n",(6,2,1,0),(8,2,0,0)),
    ]:
        yield ("join_"+name,
               f"For length n and state s, save {hot} when {rule}, otherwise save {cold}. Return the old state.",
               f"n = len(xs)\nv = {hot} if {pred} else {cold}\nreturn s, v", simple(
                   (2,1,0),(3,2),(5,4,0),cmp,*branch(3,(1,1,2),(2,1,2)),
                   *block(1,0,0),op0,*jump(3,1,2),*block(2,0,0),op1,*jump(3,1,2),
                   *block(3,0,0),(4,1),(13,0)))


def loop_calls():
    for k,(name, label, expr, _) in enumerate(CALLS):
        yield ("loop_call_"+name, "For each reading, add its zero-based index first. Use a function to "+
               label+" that value. Return the sum of those function results.",
               f"a = 0\nfor i in range(len(xs)):\n    v = xs[i]+i\n    a += {expr}\nreturn a, s",
               scan([(6,6,4,1),(12,7,1,6),(6,8,2,7)],8,suffix=subroutine(k)))


def compose():
    for first,second in ((1,2),(0,1),(2,0),(2,1),(1,3),(0,2),(3,2),(2,3)):
        a, b = CALLS[first], CALLS[second]
        yield (f"compose_{a[0]}_{b[0]}",
               f"Call two routines on the saved value. First {a[1]} it, then {b[1]} the result. Return the final number.",
               f"v = s\nv = {a[2]}\nreturn {b[2]}, s",
               simple((3,1),(12,2,1,1),(12,3,2,2),(13,3),*subroutine(first),*subroutine(second,2)))


def records():
    for k, (title,script,ops) in enumerate([
        ("its previous value plus the original saved number", "x+s", [(3,6),(6,9,4,6)]),
        ("the old value squared minus its zero-based index", "x*x-i", [(8,6,4,4),(7,9,6,1)]),
        ("the zero-based index minus the old value", "i-x", [(7,9,1,4)]),
        ("one for a value above state and zero otherwise", "int(x>s)", [(3,6),(9,9,6,4)]),
        ("the old value times its one-based position", "x*(i+1)", [(6,6,1,3),(8,9,4,6)]),
        ("the old value plus its square", "x+x*x", [(8,6,4,4),(6,9,4,6)]),
        ("twice the old value minus state", "(x+x)-s", [(3,6),(6,7,4,4),(7,9,7,6)]),
        ("one for a value equal to its zero-based index and zero otherwise", "int(x==i)", [(10,9,4,1)]),
    ]):
        yield (f"records_{k}", "Replace each record in place with "+title+
               ". Store the sum of the replacements as state, but return the prior state.",
               f"a = 0\nfor i in range(len(xs)):\n    x = xs[i]\n    xs[i] = {script}\n    a += xs[i]\nreturn s, a",
               scan([*ops,(19,0,1,9),(6,10,2,9)],10)[:-1]+[(3,1),(4,0),(13,1)])




def development():
    for key, summary, op, src in [
        ("spread", "state times length", 8, "s*n"),
        ("deficit", "state minus length", 7, "s-n"),
        ("mix", "state plus length", 6, "s+n"),
        ("same", "one when state equals length, zero otherwise", 10, "int(s==n)"),
    ]:
        for keep in (False,True):
            tail = " Save the answer." if keep else " Leave state unchanged."
            yield ("dev_"+key+str(int(keep)), "Square the quantity defined as "+summary+"."+tail,
                   f"n = len(xs)\ny = {src}\nz = y*y\nreturn z, "+("z" if keep else "s"),
                   simple((3,1),(2,2,0),(op,3,1,2),(8,4,3,3),*([(4,4)] if keep else []),(13,4)))


def panel():
    for row in training():
        yield "train","train",row
    for row in development():
        yield "dev","dev",row
    for category,row in familiar():
        yield "test",category,row
    for category, generator in (("C",nested),("C",early),("C",joins),
                                ("C",loop_calls),("D",compose),("E",records)):
        for row in generator():
            yield "test",category,row


def inputs(family, split, fresh=False):
    rng = random.Random("reflex19/"+split+"/"+family)
    # Cases distinguished from v18 and from other splits. Include both sides
    # of comparisons, equality, duplicate pairs and nonempty low-arity lists.
    visible = [([2,-3,4,0],5), ([-2,2,-2,7,-4],-2), ([3,1,3],3)]
    hidden = [([],0), ([0],0), ([MIN],MIN), ([MAX],MAX), ([MAX,1,-1],1),
              ([MIN,-1,1],-1), ([0,MIN,MAX],0), ([-1,0,1],MIN), ([],MAX),
              (list(range(64)),4), ([-1]*64,MAX), ([2,2,2,3],2), ([7,-7,0],3),
              ([1],-1), ([MAX,MAX],2), ([MIN,MAX,-1],-1), ([3,1,2,3],4)]
    if fresh:
        # Familiar controls use disjoint visible and hidden (input, state)
        # pairs even when they exercise the same historical witness.
        visible = [([8,-2,7],-3), ([3,2,5,-4,-1],1), ([0],128)]
        hidden = [([],7), ([0,0],4), ([MIN],1), ([MAX],-3), ([MAX,1],3),
                  ([MIN,-1],9), ([2,-1],MIN), ([0,1,-1],MAX), ([2]*64,0)]
        forbidden = sum(inputs(family,"train"), []) + sum(previous.inputs(family), [])
        assert not any(a in forbidden for a in visible)
        hidden = [a for a in hidden if a not in forbidden]
    else:
        forbidden = []
    while len(hidden)<40:
        xs = [rng.choice([0,rng.randint(-10,10),rng.randint(-24,24)]) for _ in range(rng.randrange(1,33))]
        s = rng.choice([rng.choice(xs),len(xs),rng.randint(-17,17)])
        if (xs,s) not in hidden+visible+forbidden:
            hidden.append((xs,s))
    return visible,hidden


def dataset():
    pairs = []
    historical = {a[0] for a in list(previous.training())[:26]}
    for split, cohort, (family, request, body, program) in panel():
        source = "def solve(xs, s):\n    "+body.replace("\n","\n    ")
        actions = pad(program)
        try:
            rows = lower(actions)
        except ValueError as exc:
            raise ValueError(f"{family}: {exc}") from exc
        public, hidden = [[[x,s,*text_run(source,x,s)] for x,s in cases] for cases in inputs(family,split,cohort in ('A','B'))]
        pairs.append(dict(id=split+"."+family, split=split, cohort=cohort, family=family,
                          request=request, actions=actions, rows=rows, source=source,
                          public=public, hidden=hidden,
                          teacher="v18" if family in historical else "authored"))
    return pairs


def history():
    v18 = previous.dataset()
    legacy = {f"v16.{name}":rows for name,rows in PROGRAMS.items()}
    for kind, bank in [("train",examples.train()),("directed",examples.directed())]:
        legacy.update({f"v17.{kind}.{name}":task[0] for name,task in bank.items()})
    legacy.update({f"v18.{r['id']}":r['rows'] for r in v18})
    return legacy, {canonical(r["actions"]) for r in v18}


def audit(pairs):
    assert len({p["request"] for p in pairs})==len({p["id"] for p in pairs})==len(pairs)
    section = {k:[p for p in pairs if p["cohort"]==k] for k in ("train","dev",*"ABCDE")}
    assert [len(section[k]) for k in ("dev",*"ABCDE")]==[8,8,8,16,8,8]
    train = {canonical(p["actions"]) for p in section["train"]}
    dev = {canonical(p["actions"]) for p in section["dev"]}
    assert len(train)>=128 and train.isdisjoint(dev)
    legacy, old_graphs = history()
    report = {}
    for cohort, part in section.items():
        keys = {canonical(p["actions"]) for p in part}
        if cohort in ("A","B"):
            assert keys<=train
        if cohort in ("C","D","E"):
            assert keys.isdisjoint(old_graphs | train | dev),cohort
        report[cohort] = dict(tasks=len(part), canonical=len(keys), train_overlap=len(keys & train),
                              v18_overlap=len(keys & old_graphs),
                              coarse=len({canonical(p["actions"], True) for p in part}),
                              max_actions=max(len(p["actions"]) for p in part),
                              max_rows=max(len(p["rows"]) for p in part),
                              checks=0, overflows=0, max_steps=0)
    report["training_control_flows"] = len({
        tuple(tuple((op,*fields[1:]) if op==15 else (op,*fields) if op==14 else (op,)
                    for op,*fields in effects if op in (12,13,14,15))
              for _,_,effects in canonical(p["actions"]))
        for p in section["train"]
    })
    # Compare observable behavior, not just encoding. Include all retained
    # executable train objects, the previous graph corpus and v16/17 witnesses.
    bank = {**legacy, **{r["id"]:r["rows"] for r in section["train"]+section["dev"]}}
    overlaps = {}
    with tempfile.TemporaryDirectory() as work:
        run, trace, _ = engines(Path(work))
        for p in pairs:
            assert p["rows"]==lower(p["actions"]) and len(p["actions"])<=96
            assert len(p["public"])==3 and len(p["hidden"])==40
            cases = p["public"]+p["hidden"]
            assert len({(tuple(x),s) for x,s,*_ in cases})==43
            stats = report[p["cohort"]]
            for x,s,*want in cases:
                got = run(p["rows"],x,s)
                assert want[0] in (0,6) and list(got[:4])==want,(p["id"],x,s,got,want)
                assert trace(p["rows"],x,s)==got
                stats["checks"] += 1
                stats["overflows"] += want[0]==6
                stats["max_steps"] = max(stats["max_steps"], got[-1])
            if p["split"]=="test":
                hits = [key for key,rows in bank.items() if all(
                    list(run(rows,x,s)[:4])==want for x,s,*want in cases)]
                if hits:
                    overlaps[p["id"]] = hits
                assert bool(hits)==(p["cohort"] in ("A","B")), (p["id"], hits)
    report["historical_and_retained"] = len(bank)
    report["behavioral_overlap"] = overlaps
    return report


if __name__=="__main__":
    data = dataset()
    summary = audit(data)
    blob = json.dumps(data,sort_keys=True,separators=(",",":")).encode()
    if len(sys.argv)>1:
        Path(sys.argv[1]).write_bytes(blob)
    print(json.dumps(dict(sha256=hashlib.sha256(blob).hexdigest(),cohorts=summary),indent=2))
