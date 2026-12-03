"""Offline fixtures. None of the labels, prompt generators or teachers enter inference."""
from dataclasses import asdict, dataclass
import random

PREFERRED = ("", "interactive", "image", "indexing")
EVENT = {4: "worker failure", 5: "user input", 7: "job cancellation"}
GATE = {10: "interactive work", 5: "resident memory", 6: "pool CPU"}
SEEDS = (42, 91, 137)
MODES = ("native", "typed", "assembly")


@dataclass(frozen=True)
class Law:
    preferred: int
    gate: int
    threshold: int
    batch: int
    deadline: int
    extra: int

    @property
    def events(self):
        return sorted([1, 2, 3, 6, self.extra])


INITIAL = Law(1, 10, 0, 20, 80, 4)
REVISED = Law(2, 10, 0, 10, 40, 4)


def teacher(law, revision):
    # Finite v6 SSA; SAVE has one new integer result, absolute next queue age.
    return [[1, revision], [2, 2, 1], [2, 1, law.preferred], [2, 3, 1, 2],
            [2, 2, law.gate], [2, 1, law.threshold], [2, 5, 4, 5],
            [2, 2, 7], [2, 1, law.batch], [2, 5, 8, 7],
            [2, 6, 6, 9], [2, 1, law.deadline], [2, 5, 11, 7],
            [2, 7, 10, 12], [2, 7, 3, 13], [2, 1, 1], [2, 1, 0],
            [2, 9, 3, 15, 16], [2, 4, 15, 16], [2, 9, 6, 8, 11],
            [2, 1, -1], [2, 9, 14, 20, 19], [3, 14, 17, 18, 21],
            *[[4, 100 + k] for k in law.events], [5]]


def duration(n, unit):
    if unit == "s":
        return f"{n / 1000:g} seconds"
    return f"{n} {unit}"


def clauses(law, form, unit):
    pref = PREFERRED[law.preferred]
    lo, hi = duration(law.batch, unit), duration(law.deadline, unit)
    cap, extra = law.threshold, EVENT[law.extra]
    gates = {
        10: ("when interactive work is idle", "once the interactive queue empties",
             "if no interactive jobs remain", "provided nobody is waiting for interactive work",
             "once the interactive backlog clears"),
        5: (f"when resident memory is at most {cap} MiB", f"if RAM use stays below or equal to {cap} MiB",
            f"with memory consumption capped at {cap} MiB", f"provided the footprint stays within {cap} MiB",
            f"while at most {cap} MiB of RAM is occupied"),
        6: (f"when pool CPU is at most {cap} ms", f"if CPU use stays below or equal to {cap} ms",
            f"with processor time capped at {cap} ms", f"provided CPU consumption stays within {cap} ms",
            f"while at most {cap} ms of processor time has accrued")}
    prior = (f"Run {pref} jobs immediately and first.", f"Favor {pref} work without delay.",
             f"Give {pref} jobs immediate priority.", f"Put {pref} tasks straight through at the head of the line.",
             f"The fast lane is for {pref} requests; get them going immediately.")[form]
    batch = (f"Batch remaining jobs for at least {lo} {gates[law.gate][form]}.",
             f"Other jobs may start after a batch delay of {lo}, {gates[law.gate][form]}.",
             f"For the rest, set a batching floor of {lo}, {gates[law.gate][form]}.",
             f"Hold everything else for {lo} before releasing it, {gates[law.gate][form]}.",
             f"Only group and release the rest {gates[law.gate][form]}, after waiting {lo}.")[form]
    deadline = (f"Override every delay at a maximum age of {hi}.",
                f"Never defer a job past {hi}, even under pressure.",
                f"The hard maximum wait is {hi}, regardless of load.",
                f"Whatever the machine is doing, by {hi} the job must be eligible.",
                f"Nobody may stay parked longer than {hi}, even if capacity is tight.")[form]
    event = (f"Wake on arrivals, timers, completions, resource changes and {extra}.",
             f"Listen for new work, timers, completion, resource updates and {extra}.",
             f"Observe arrival, timeouts, completions, available resources and {extra}.",
             f"Reconsider after arrival, a timer, completion, changed capacity or {extra}.",
             f"Start another pass for incoming jobs, timer expiration, a finished job, free capacity or {extra}.")[form]
    return [prior, batch, deadline, event]


def prompt(law, forms, unit, order, revision):
    parts = [clauses(law, f, unit)[i] for i, f in enumerate(forms)]
    return ("Replace the installed rule. " if revision else "") + " ".join(parts[i] for i in order)


def demo_cases():
    return {f"{kind}_{form}": dict(prompt=prompt(law, [index] * 4, "ms", (0, 1, 2, 3), revision),
                                     law=asdict(law), revision=revision)
            for form, index in (("canonical", 0), ("independent", 3))
            for kind, law, revision in (("initial", INITIAL, 0), ("revision", REVISED, 1))}


def rows(split):
    randomizer = random.Random({"train": 617, "validation": 618, "test": 619}[split])
    cohorts = ({"train": ["support"] * 720, "validation": ["validation"] * 72,
                "test": sum(([name] * 32 for name in ("wording", "values", "composition", "replacement")), [])}[split])
    cases = []
    used = set()
    for cohort in cohorts:
        while True:
            pref = randomizer.randrange(1, 4)
            gate = randomizer.choice((10, 5, 6))
            extra = randomizer.choice((4, 5, 7))
            held = (pref, gate, extra) in ((1, 5, 7), (2, 6, 4), (3, 10, 5))
            if held != (cohort == "composition"):
                continue
            batch = randomizer.choice((13, 23, 37) if cohort == "values" else (5, 10, 20, 30))
            deadline = randomizer.choice((47, 71, 113) if cohort == "values" else (40, 60, 80, 100))
            threshold = 0 if gate == 10 else randomizer.choice((7, 19) if cohort == "values" else (4, 8, 16))
            law = Law(pref, gate, threshold, batch, deadline, extra)
            rev = 1 if cohort == "replacement" else randomizer.randrange(2)
            independent = cohort in ("wording", "replacement")
            forms = [randomizer.choice((3, 4) if independent else (0, 1, 2)) for _ in range(4)]
            order = list(range(4))
            randomizer.shuffle(order)
            unit = randomizer.choice(("ms", "milliseconds", "s"))
            wording = prompt(law, forms, unit, order, rev)
            if wording not in used:
                break
        used.add(wording)
        cases.append(dict(id=f"{split}.{len(cases):04d}", cohort=cohort, prompt=wording, revision=rev, law=asdict(law)))
    return cases
