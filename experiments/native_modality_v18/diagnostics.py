"""Privileged reference-prefix diagnostics only. No inference and no live repair."""
from collections import Counter
import ctypes
import json
from pathlib import Path
import sys
import tempfile

from experiments.native_modality_v17.corpus.build import engines
from experiments.native_modality_v17.evaluate import blocks as r16_blocks, valid
from reflex.graph import lower


# Roles describe the reference action, never an address in a generated state.
# Each character covers one active field. D defines a result, V consumes a
# value, M and I identify a memory reference and index, C a branch predicate,
# B a branch target, F a call target, T topology and L a literal or kind.
ROLES = ("", "D", "DM", "D", "V", "DL", "DVV", "DVV", "DVV", "DVV", "DVV",
         "DV", "DFV", "V", "B", "CBB", "DVL", "M", "DMI", "MIV", "DVV", "DVV",
         "TT", "T", "DT", "TV")
AXES = {
    "condition": "C", "destinations": "B", "call_targets": "F",
    "memory": "MI", "dependencies": "V", "definitions": "D", "literals": "L",
    "topology": "TBF", "bindings": "DVMIC", "all_fields": "DVMICBTFL",
}
STRUCTURAL = {12, 13, 14, 15, 22, 23, 24, 25}


def read(path):
    return json.loads(path.read_bytes())


def roles(row, graph):
    if not graph and row[0] == 15:
        return "CB"
    return ROLES[row[0]]


def intervals(rows, graph):
    if not graph:
        return r16_blocks(rows)
    starts = [i for i, row in enumerate(rows) if row[0] == 23]
    # Function declarations belong to the corresponding entry block.
    starts = [i - 1 if rows[i-1][0] == 22 else i for i in starts]
    return list(zip(starts, starts[1:] + [len(rows)]))


def trial(program, graph, cases, run, lib):
    try:
        rows = lower(program) if graph else program
    except ValueError:
        return "invalid"
    if not valid(lib, rows):
        return "invalid"
    for xs, s, *truth in cases:
        got = list(run(rows, xs, s)[:4])
        if got != truth:
            return f"trap_{got[0]}" if got[0] else "wrong"
    return "correct"


def evaluate(item, pred, name, run, lib):
    graph = name not in ("sequential", "matched")
    if graph:
        ref, cases = item["actions"], item["hidden"]
        tf, given = pred["teacher_" + name], pred["structure_" + name]
    else:
        ref = item["rows"]
        cases = (item["hidden"] if name == "matched" else
                 [[x, s, 0, y, ns, x] for x, s, y, ns in item["cases"][3:]])
        tf, given = pred["teacher"], pred["teacher_op"]
    assert item["id"] == pred["id"] and len(cases) == 40
    assert len(tf) == len(given) == len(ref) + 1 and given[-1][0] == 0
    assert all(len(r) == (6 if graph else 4) for r in tf + given + ref)
    hits, totals = Counter(), Counter()

    def check(key, hit):
        hits[key] += int(hit)
        totals[key] += 1

    check("stop_at_reference_end", tf[-1][0] == 0)
    tf, given = tf[:-1], given[:-1]
    exact_topology = True
    # Field predictions conditioned on the right role are available in given.
    # A hierarchical decoder fills the operation *inside* the reference hole.
    forced = []
    for r, t, g in zip(ref, tf, given, strict=True):
        assert roles(r, graph) == roles(g, graph) or (
            name == "hierarchy" and {r[0], g[0]} <= {2, 11})
        forced.append([r[0], *g[1:]])
        check("opcode", t[0] == r[0])
        check("action", t == r)
        if r[0] not in STRUCTURAL:
            check("computational_opcode", t[0] == r[0])
        if r[0] in (9, 10):
            check("comparison_opcode", t[0] == r[0])
        if name == "hierarchy" and r[0] in (1, 2, 3, 6, 7, 8, 9, 10, 11, 20, 21):
            check("conditional_fill", g[0] == r[0])
        if r[0] in STRUCTURAL or t[0] in STRUCTURAL:
            exact_topology &= t[0] == r[0]
        if r[0] in (14, 15):
            check("branch_row", t == r)
        for j, kind in enumerate(roles(r, graph), 1):
            if kind in "TBF":
                exact_topology &= t[j] == r[j]
            for label, kinds in AXES.items():
                if kind in kinds:
                    check("given_" + label, g[j] == r[j])
                    check("joint_" + label, t[0] == r[0] and t[j] == r[j])
    check("exact_topology", exact_topology)
    check("exact_sequence", tf == ref)

    def test(sequence):
        return trial(sequence, graph, cases, run, lib)

    trials = dict(reference=test(ref), prefix=test(tf), plan=test(given), op=test(forced))
    assert trials["reference"] == "correct", item["id"]
    # Hold everything else fixed: restore one group of operands to the
    # forced-op tape, and in reverse inject only its errors into a reference.
    for axis, kinds in AXES.items():
        fix = [r.copy() for r in forced]
        inject = [r.copy() for r in ref]
        changed = False
        for i, r in enumerate(ref):
            for j, kind in enumerate(roles(r, graph), 1):
                if kind in kinds:
                    changed |= forced[i][j] != r[j]
                    fix[i][j] = r[j]
                    inject[i][j] = forced[i][j]
        trials["fix_" + axis] = test(fix)
        trials["inject_" + axis] = test(inject)
        check("changed_" + axis, changed)
        if changed:
            check("harmful_" + axis, trials["inject_" + axis] != "correct")
            if trials["op"] != "correct":
                check("rescued_" + axis, trials["fix_" + axis] == "correct")
    trials["inject_opcode"] = test([[t[0], *r[1:]] for t, r in zip(tf, ref)])
    # Keep predicted computation and privileged complete control rows. This
    # differs from forcing all operations and then correcting only labels.
    trials["control_rows"] = test([r if r[0] in STRUCTURAL else t for t, r in zip(tf, ref)])
    for a, b in intervals(ref, graph):
        check("block_exact", tf[a:b] == ref[a:b])
        result = test(ref[:a] + tf[a:b] + ref[b:])
        check("block_valid", result != "invalid")
        check("block_substitution", result == "correct")
        if tf[a:b] != ref[a:b]:
            check("different_block_substitution", result == "correct")
    return dict(id=item["id"], hits=dict(hits), totals=dict(totals), trials=trials)


def summarize(rows):
    assert rows
    hits, totals = Counter(), Counter()
    for row in rows:
        hits.update(row["hits"])
        totals.update(row["totals"])
    scores = {k: [hits[k], n] for k, n in totals.items()}
    for axis in AXES:
        for key in ("harmful_", "rescued_"):
            scores.setdefault(key + axis, [0, 0])
    trials = {}
    for key in rows[0]["trials"]:
        outcomes = Counter(row["trials"][key] for row in rows)
        trials[key] = dict(correct=outcomes["correct"], valid=len(rows)-outcomes["invalid"],
                           n=len(rows), statuses=dict(outcomes))
    return dict(counts=scores, execution=trials, by_id={r["id"]: r["trials"] for r in rows})


def main(pairs, models, original, out):
    current = read(pairs)
    old = read(original / "data/pairs.json")
    report = {}
    with tempfile.TemporaryDirectory() as work:
        run, _, _ = engines(Path(work))
        lib = ctypes.CDLL(str(Path(work) / "machine.so"))
        for model in ("coder-17-distill", "small-18-full", "small-19-full", "coder-18-full"):
            legacy = model == "coder-17-distill"
            root = original / "models" if legacy else models
            entries = read(root / model / "predictions.json")
            bank = {p["id"]: p for p in entries}
            corpus = old if legacy else current
            assert len(bank) == len(entries)
            assert set(bank) == {p["id"] for p in corpus if p["split"] != "train"}, model
            for arm in (("sequential",) if legacy else ("symbolic", "hierarchy")):
                key = model + "/" + arm
                rows = [evaluate(item, bank[item["id"]], arm, run, lib)
                        for item in corpus if item["split"] == "test"]
                report[key] = summarize(rows)
                scores = report[key]["counts"]
                print(key, {n: scores[n] for n in ("opcode", "given_destinations",
                      "given_condition", "given_bindings", "block_substitution")}, flush=True)
    out.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
