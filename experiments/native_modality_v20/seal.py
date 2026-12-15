"""Independent offline evaluation steward. Never import in proposal or fit jobs."""
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
import random
import sys
import tempfile

from reflex.graph import lower
from reflex.regions import ARITIES, build, edit
from experiments.native_modality_v17.corpus.build import engines
from experiments.native_modality_v19.verify import relabel
from .oracle import oracle


# Manual specifications. Digits are numerical options in public region order.
# Excluding K (calibration), no adjustment is allowed once the seal is published.
PANELS = {
    "K": [
        ("00030001", "Save and return the sum of all the squared readings."),
        ("01210000", "Before the first zero, count strictly negative readings."),
        ("03100000", "Sum positives before encountering the saved number."),
        ("01000030", "Sum up to but excluding the first zero. Return the larger of that and state."),
        ("00200020", "Square the sum of all negative values."),
        ("11300001", "Starting at state, add each reading equal to state before the first zero. Save and return the result."),
        ("12001010", "Start with state and subtract readings before the first negative in turn. Return the absolute value."),
        ("13400201", "Before the first occurrence of state, take only nonzero readings. Add them to state in order, then add their count. Return and save."),
    ],
    "A": [
        ("00000000", "What do I get by adding every entry from left to right, starting at zero?"),
        ("00100000", "Discard zero and negative entries and total the rest."),
        ("00210000", "How many readings fell strictly below zero?"),
        ("00030000", "Give the total energy, adding the square of each reading."),
        ("10001001", "Deduct each successive entry from state. Keep and report the resulting balance."),
        ("20002000", "Take the product of successive entries starting at one."),
        ("00310001", "Count exact matches to the saved number. Store the count and return it."),
        ("00410000", "Tell me the number of entries different from zero."),
    ],
    "B": [
        ("01100000", "Return the sum of positive entries before the first zero."),
        ("01110000", "How many strictly positive values occur before the first zero?"),
        ("01200000", "Total only negative readings up to but not including the first zero."),
        ("01310000", "Before reaching zero, count matches to state."),
        ("02110000", "Count positive readings, stopping at the first negative."),
        ("03210000", "Return the count of negatives before the first value equal to state."),
        ("03410000", "Count nonzero readings before the first occurrence of state."),
        ("01000010", "Return the absolute value of the sum of readings before the first zero."),
        ("03000030", "Sum values before the first match to state. Report the larger of that sum and state."),
        ("00110020", "Count positive readings and square the count."),
        ("00210020", "Return the square of the number of negative readings."),
        ("00100020", "Add all positive readings, then square the total."),
    ],
    "C": [
        ("11100001", "Credit positive readings to state until zero is seen. Store and return the new balance."),
        ("01320001", "Sum zero-based positions of state matches before the first zero. Save and return the sum."),
        ("01230001", "Sum squares of negative readings before reaching zero. Return and store the total."),
        ("03220000", "Up to the first match to state, add the original zero-based indices of negative entries."),
        ("03100200", "Sum the positive entries before the first state match. Add their count to that sum."),
        ("02300100", "Stop at the first negative. For each match to state, add the reading to a running sum. Return that sum plus the total of its updated values."),
        ("11040011", "Starting from state, add each reading minus state before the first zero. Save and return the magnitude of the result."),
        ("13000031", "Add readings to state up to but excluding the first match to original state. Keep and report the larger of this total and original state."),
        ("10201021", "Begin at state and subtract each negative entry. Square the result. Return and save that square."),
        ("00420021", "Total the zero-based indices of nonzero entries. Store and return the square of this total."),
        ("00310021", "Count occurrences of the saved number. Replace state with the square of this count and return it."),
        ("03440000", "Before the first state match, total the differences from state, taking each nonzero reading minus state."),
    ],
    "D": [
        ("13141131", "Before the first state match, keep positives. From state subtract each kept value minus original state. Sum all updated balances, add the final balance, and take the maximum with original state. Save and return."),
        ("21202111", "Until the first zero, multiply negatives into a product starting at one. Total all updated products, then add the final product. Save and return the absolute value."),
        ("03230220", "Stop before the first reading equal to state. Sum squares of negatives, add the number of negatives, then square the result."),
        ("11121121", "Stop at zero. From state, subtract original zero-based indices of positive readings. Accumulate all updated balances. Add the final balance to this accumulation, square, save and return."),
        ("22302231", "Before the first negative, multiply readings equal to state from a starting value of one. Add the count of matches and take the maximum with state. Save and return."),
        ("13440110", "Up to the first match to state, start with state and add each nonzero reading minus original state. Sum all updated balances and add the final balance. Return its magnitude."),
        ("11231230", "Start from state. Before reaching zero, deduct the square of each negative reading. Add the count of those deductions and return the larger of this and original state."),
        ("03421111", "Before the first state match subtract original zero-based indices of nonzero entries from zero. Add the sum of all updated balances to the final balance. Return and store its absolute value."),
    ],
    "E": [
        ("01210001", "Count negative readings up to the first zero. Return and save this count."),
        ("02310000", "Count exact matches to state before the first negative reading."),
        ("03200001", "Total the negative entries that precede the first state match. Return and save the total."),
        ("03120000", "Add the zero-based indices of positive readings before reaching the saved number."),
        ("13001010", "Subtract entries from state until the first match to original state, excluding it. Return the magnitude of the final balance."),
        ("11001031", "Deduct entries before the first zero from state. Save and return the greater of the result and original state."),
        ("00410020", "Return the square of the count of nonzero entries."),
        ("00200021", "Square the total of negative entries. Save that square and return it."),
    ],
}

# Every setup is itself a live user request. A failed setup blocks acceptance.
GUEST = [
    ("02000030", "Before the first negative sum all values. Return the larger of the sum and state."),
    ("00000100", "Sum entries. After each entry add the updated sum to a second total starting at zero. Return the sum plus that total."),
    ("01120000", "Stop at the first zero. Add the zero-based indices of strictly positive values before it."),
    ("00110021", "Count positive values. Square that count and save and return the square."),
    ("01230000", "Correct this. Stop at zero and return the sum of squares of negative entries only."),
    ("11110001", "Change this. Add one to state for every positive reading before the first zero. Save and return the result."),
]
SETUP = [
    ("00010000", "Count all entries."),
    ("00000001", "Save and return the sum of all entries."),
]

HI = (1 << 31)-1
LO = -(1 << 31)
PROBES = [([2,-3,4,0],5), ([], -2), ([3,6,0,-1],1)]
EXAMPLES = [([2,-3,4,0,-2],4), ([0,-4,1,-1],-4), ([1,2,-1,1],2),
            ([-2,-1,0,2],-1), ([3,0,-4,3],0), ([1,1,1,2,-1],-2)]


def bytes_of(data):
    return json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(bytes_of(data)).hexdigest()


def reserved(v):
    _, stop, gate, _, _, _, post, _ = v
    return bool((stop and gate) or (stop and post in (1,3)) or (gate and post == 2))


def hidden(key, examples):
    # Exhaustive finite cube and separate directed boundary and random examples.
    tests = [(list(xs),s) for n in range(3) for xs in product((-1,0,1), repeat=n)
             for s in (-1,0,1)]
    tests += [([],LO), ([],HI), ([HI],HI), ([LO],LO), ([HI,1,-1],3),
              ([LO,-1,1],-3), ([HI,LO,0],-1), ([LO,HI,1],0), ([0,HI,1],HI),
              ([46340,46341],0), ([-46340,-46341],1), ([1,LO,HI],HI),
              ([HI,-1,HI],LO), ([LO,LO],HI), ([-1]*64,0), ([2]*64,1),
              (list(range(64)),3), ([HI,HI,-1,0],HI), ([0,1,LO],LO),
              ([1,-2,3,-4,5,0,-6],3), ([2,3,-2,0],2), ([1,2,3,4],0),
              ([2,2,3,5],2), ([-2,0,3,-2,0],-2), ([0,0,0,0],2)]
    rng = random.Random("v20-eval-" + key)
    while len(tests) < 96:
        xs = [rng.randint(-9,9) for _ in range(rng.randint(3,64))]
        sample = xs, rng.choice([rng.choice(xs), rng.randint(-7,7), LO, HI])
        if sample not in tests and sample not in examples:
            tests.append(sample)
    assert len(set((tuple(x), s) for x,s in tests+examples)) == len(tests)+len(examples)
    return tests


def record(cohort, pair):
    digits, prompt = pair
    v = list(map(int, digits))
    assert len(v) == len(ARITIES) and all(0 <= x < k for x,k in zip(v, ARITIES))
    if cohort in ("B","C","D","E"):
        assert reserved(v)
    key = digest(["reflex20", prompt])[:12]
    examples = PROBES if cohort in ("guest","setup") else EXAMPLES

    def labels(pairs):
        return [[xs,s,*oracle(v,xs,s)] for xs,s in pairs]

    public = labels(examples)
    assert all(y is not None for _,_,y,_ in public)
    return dict(id=key, request=prompt, cohort=cohort, v=v, public=public,
                hidden=labels(hidden(key, examples)))


def panels():
    rows = {k:[record(k,p) for p in items] for k,items in PANELS.items()}
    final = sorted(sum((rows[k] for k in "ABCDE"), []), key=lambda r:r["id"])
    guests = [record("guest", p) for p in GUEST]
    setups = [record("setup", p) for p in SETUP]
    for g, setup in zip(guests[4:], setups, strict=True):
        assert sum(a!=b for a,b in zip(g["v"],setup["v"])) >= 2
        g["setup"] = setup
    all_tasks = rows["K"] + final + guests + setups
    for field in ("id","request","v"):
        assert len({digest(t[field]) for t in all_tasks}) == len(all_tasks), field
    return final, guests, rows["K"], all_tasks


def trajectory(target, initial=None):
    v = [0]*8 if initial is None else list(initial)
    start = v.copy()
    commands, states = [], []

    def step():
        graph = build(v)
        sizes = []
        for row in graph:
            if row[0] == 23:
                sizes.append(0)
            if row[0] != 22:
                sizes[-1] += 1
        # Structured source depth counts the loop + nested break and gate.
        depth = 1 + int(bool(v[1])) + int(bool(v[2]))
        states.append(dict(v=list(v), graph=graph, sizes=sizes, depth=depth,
                           lowered_rows=len(lower(graph))))
    step()
    for i, value in enumerate(target):
        if v[i] != value:
            command = [i,value]
            commands.append(command)
            v = edit(v, [command])
            step()
    assert v == list(target) == edit(start, commands)
    return dict(start=start, commands=commands, states=states, action_count=len(commands))


def verify(row, run, traced, start=None):
    path = trajectory(row["v"], start)
    graph = path["states"][-1]["graph"]
    # Independent verifier also accepts layout changes and a distinct implementation
    # of the induction step (subtract -1 in place of add 1).
    alt = alternate(graph)
    other = relabel(graph, int(row["id"],16))
    variants = [lower(g) for g in (graph, alt, other)]
    peaks = [0]*len(variants)
    overflow = 0
    cases = row["public"] + row["hidden"]
    for xs,s,y,t in cases:
        overflow += int(y is None)
        want = (6,0,s,xs) if y is None else (0,y,t,xs)
        for i, code in enumerate(variants):
            actual = run(code,xs,s)
            if actual[:4] != want or traced(code,xs,s) != actual:
                raise ValueError(f"{row['id']} variant {i} witness disagreement")
            peaks[i] = max(peaks[i],actual[4])
    if row["cohort"] in ("guest","setup"):
        assert max(peaks)<=4096
    return dict(id=row["id"], trajectory=path, alternate=alt, relabel=other,
                peaks=peaks, overflow=overflow, cases=len(cases), exhaustive=39)


def alternate(graph):
    # The update block uses IMM 1 both for increment and possibly the term/count.
    # Insert a separate -1 so neither consumer of the original constant changes.
    out = []
    replaced = 0
    for op,a,b,c,d,e in graph:
        if op == 23:
            update = a == 4
        if op == 6 and update and (a,b,c) == (5,1,4):
            out.append([5,12,-1,0,0,0])
            op, c = 7, 12
            replaced += 1
        out.append([op,a,b,c,d,e])
    assert replaced == 1 and len(out)<=96
    return out


def seal(folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    rows, guests, calibration, all_tasks = panels()
    with tempfile.TemporaryDirectory() as work:
        run, traced, _ = engines(Path(work))
        proofs = [verify(r, run, traced, r.get("setup",{}).get("v")) for r in all_tasks]
    public = [{k:r[k] for k in ("id","request","public")} for r in rows]
    files = {"public":public, "private":rows, "guest":guests, "calibration":calibration,
             "blocked":sorted(digest(r["v"]) for r in all_tasks), "witnesses":proofs}
    counts = Counter(r["cohort"] for r in all_tasks)
    manifest = dict(sha256={}, counts=counts, total=len(proofs), checks=sum(p["cases"] for p in proofs),
                    overflows=sum(p["overflow"] for p in proofs), variants=3,
                    max_fuel=max(max(p["peaks"]) for p in proofs))
    for name, obj in files.items():
        path = folder / (name+".json")
        with path.open("xb") as f:
            f.write(bytes_of(obj))
        manifest["sha256"][path.name] = digest(obj)
    with (folder/"manifest.json").open("xb") as f:
        f.write(bytes_of(manifest))
    print(bytes_of(manifest).decode())


def check_holdouts(rows, exclusions):
    """Prove disjointness against the actual sampled corpus and development split."""
    from .corpus import design, topology
    trained = set()
    for part in design(exclusions):
        trained.update(topology(build(v)) for v in part)
    reserved_targets = [r for r in rows if r["cohort"] in "BCDE"]
    held = {topology(build(r["v"])) for r in reserved_targets}
    if not held.isdisjoint(trained):
        raise ValueError("held-out control topology leakage")
    return dict(train_dev_shapes=len(trained), reserved_shapes=len(held),
                reserved_tasks=len(reserved_targets))


def local_graphs(v):
    """Enumerate G18 operator and single-source substitutions in known signatures."""
    from reflex.graph import inspect_graph
    rows = build(v)
    # Substitute one instruction using the same result and extant operand slots.
    # JMP/JZ/RET topology and definitions, labels and immediates are fixed.
    for i, row in enumerate(rows):
        if row[0] in (6,7,8,9,10,20,21):
            for op in (6,7,8,9,10,20,21):
                if row[0] != op:
                    yield ["opcode",i,op], [*rows[:i],[op,*row[1:]],*rows[i+1:]]
    for i,j,choices in inspect_graph(rows)["compatible"]:
        for x in choices:
            if x != rows[i][j]:
                new = list(rows[i])
                new[j] = x
                yield ["source",i,j,x], [*rows[:i],new,*rows[i+1:]]


def local_audit(v, task, run):
    from .corpus import topology

    def passes(code, cases):
        for xs,s,y,t in cases:
            want = (6,0,s,xs) if y is None else (0,y,t,xs)
            if run(code,xs,s)[:4] != want:
                return False
        return True

    def neighborhood():
        for i,k in enumerate(ARITIES):
            for x in range(k):
                if x != v[i]:
                    yield ["field",i,x], build(edit(v,[[i,x]]))
        yield from local_graphs(v)

    source = build(v)
    code = lower(source)
    public = passes(code,task["public"])
    wrong = not public or not passes(code,task["hidden"])
    changed = topology(source) != topology(build(task["v"]))
    tested, invalid = Counter(), Counter()
    wins = []
    for move, rows in neighborhood():
        try:
            code = lower(rows)
        except ValueError:
            invalid[move[0]] += 1
            continue
        tested[move[0]] += 1
        if passes(code,task["public"]) and passes(code,task["hidden"]):
            wins.append(move)
    assert tested["field"] == sum(ARITIES)-len(v)
    return dict(public=public, wrong=wrong, different_topology=changed, tested=tested,
                invalid=invalid, local_wins=wins, strict=not public and changed and not wins)


def correction_audit(folder, starts):
    """Post-selection audit only. No repair or hidden feedback goes to a proposer."""
    folder = Path(folder)
    manifest = json.loads((folder/"manifest.json").read_bytes())
    for name, value in manifest["sha256"].items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest() != value:
            raise ValueError("seal mismatch")
    rows = json.loads((folder/"private.json").read_bytes())
    initial = json.loads(Path(starts).read_bytes())
    assert set(initial) == {r["id"] for r in rows}
    answers = {}
    with tempfile.TemporaryDirectory() as work:
        run, traced, _ = engines(Path(work))
        for r in rows:
            if r["cohort"] == "E":
                v = initial[r["id"]]
                proof = verify(r,run,traced,v)
                proof["audit"] = local_audit(v,r,run)
                answers[r["id"]] = proof
    record = dict(starts_sha256=hashlib.sha256(Path(starts).read_bytes()).hexdigest(),
                  holdout=check_holdouts(rows, json.loads((folder/"blocked.json").read_bytes())),
                  witnesses=answers)
    with (folder/"correction-witnesses.json").open("xb") as f:
        f.write(bytes_of(record))
    print(digest(record))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("sealing requires assertions")
    if len(sys.argv) == 3:
        correction_audit(*sys.argv[1:])
    elif len(sys.argv) == 2:
        seal(sys.argv[1])
    else:
        raise SystemExit("seal DIRECTORY [STARTS_JSON]")
