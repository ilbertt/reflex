"""Finite-panel descriptive statistics and paired, whole-goal sign randomization."""
from itertools import product
from statistics import median

from .oracle import GOALS, signature

BY_ID = {g["id"]:g for g in GOALS}


def score(r):
    return int(r["status"] == "correct")


def paired(a,b):
    # Both phrasings move together. No independence assumption across phrasings.
    assert [(r["id"],r["wording"]) for r in a] == [(r["id"],r["wording"]) for r in b]
    d = {k:sum(score(x)-score(y) for x,y in zip(a,b) if x["id"] == k) for k in BY_ID}
    observed = sum(d.values())
    null = [sum(x*s for x,s in zip(d.values(), signs)) for signs in product([-1,1],repeat=len(d))]
    return dict(correct_delta=observed, by_goal=d,
                p_two_sided=sum(abs(v) >= abs(observed) for v in null)/len(null))


def outcomes(rows):
    counts = {k:sum(r["status"] == k for r in rows) for k in ("correct","wrong","abstain")}
    n = len(rows)
    accepted = counts["correct"] + counts["wrong"]
    return dict(n=n, **counts, precision=counts["correct"]/accepted if accepted else None,
                coverage=accepted/n if n else None)


def costs(rows):
    return dict(median_ms=median(r["ms"] for r in rows) if rows else None,
                total_ms=round(sum(r["ms"] for r in rows),4),
                **{k:sum(r[k] for r in rows) for k in ("answers","forwards","protected_calls")})


def diagnostics(rows):
    # Structural matches are deliberately stricter than same observed behavior.
    initial = [r for r in rows if r.get("proposed")]
    admitted = [r for r in rows if r.get("selected")]
    missed = [r for r in initial if not r["first_correct"]]
    reuse = [r for r in admitted if r["views"] and min(r["views"][0][2:4]) >= 0]
    catalog = [r for r in rows if r["objects"]]
    def available(r):
        return set(BY_ID[r["id"]]["plan"][:2]) <= {obj[2] for obj in r["objects"]}

    def bound(r):
        resolved = {obj[0]:obj[2] for obj in r["objects"]}
        return [resolved.get(h) for h in r["views"][0][2:4]] == r["selected"][:2]
    fields = {"objects":[0,1],"binding":[2,3],"gate":[4],"all":range(5)}

    def match(p,r,key):
        return all(p[i] == BY_ID[r["id"]]["plan"][i] for i in fields[key])

    def any_correct(r):
        g = BY_ID[r["id"]]
        expected = signature(g["plan"], g["tables"])
        return any(signature(p,g["tables"]) == expected for p in r["proposed"])

    return dict(
        first_n=len(initial),
        first_structural={k:sum(match(r["proposed"][0],r,k) for r in initial) for k in fields},
        final_n=len(admitted),
        final_structural={k:sum(match(r["selected"],r,k) for r in admitted) for k in fields},
        first_correct=sum(r["first_correct"] for r in initial),
        any_emitted_correct=sum(map(any_correct,initial)),
        first_wrong=len(missed),
        corrected=sum(map(score,missed)),
        first_wrong_offline_rescues={k:sum(r["interventions"][k] for r in missed)
                                     for k in ("objects","binding","gate","objects_and_binding","full")},
        selected_execution_disagreements=sum(not r["consistent"] for r in admitted),
        reuse_outcomes=outcomes(reuse),
        both_handles_correctly_bound=sum(map(bound,reuse)),
        catalog_emitted=len(catalog), target_objects_available=sum(map(available,catalog)),
        correct_emitted_but_not_installed=sum(any_correct(r) and not score(r) for r in initial),
        reuse_calls=sum(r["reuse_calls"] for r in rows),
        initial_bytes=rows[0]["initial_bytes"], final_bytes=rows[-1]["memory_bytes"],
        max_bytes=max(r["memory_bytes"] for r in rows))


def summarize(raw):
    arms = {}
    for name, run in raw["sessions"].items():
        rows = run["rows"]
        assert [(r["id"],r["wording"]) for r in rows] == [(g["id"],w) for w in range(2) for g in GOALS]
        assert all(0 <= r["answers"] <= 3 and 0 <= r["protected_calls"] <= 4096 for r in rows)
        arm = dict(**outcomes(rows), **costs(rows), restore_ms=run["restore_ms"],
                   tested_updates=sum(r["tested"] for r in rows),
                   wordings=[outcomes([r for r in rows if r["wording"] == w]) for w in range(2)],
                   domains={d:outcomes([r for r in rows if r["domain"] == d])
                            for d in sorted({g["domain"] for g in GOALS})})
        if name == "v14":
            arm["generator_detail"] = {k:sum(r[k] for r in rows)
                                       for k in ("compact","foundation","policy_scores")}
        if name != "v14":
            arm["diagnostics"] = diagnostics(rows)
        if name == "exact":
            repeats = [r["repeat"] for r in rows if "repeat" in r]
            arm["repeats"] = dict(**outcomes(repeats), **costs(repeats))
        if name == "oracle":
            arm["wrong_oracle_wires"] = sum(r["selected"] != BY_ID[r["id"]]["plan"] for r in rows)
        arms[name] = arm
    sessions = raw["sessions"]
    return dict(arms=arms, checkpoint_bytes=raw["checkpoint_bytes"], acquisition=costs(raw["acquisition"]),
                memory_minus={k:paired(sessions["memory"]["rows"],sessions[k]["rows"])
                              for k in ("interactive_det","fresh","exact","neural")})
