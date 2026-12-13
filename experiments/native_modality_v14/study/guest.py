"""Run cold, offline v14 trials. The driver sends no graphs, rankings or repairs."""
import argparse
from contextlib import contextmanager
import gzip
import hashlib
import json
from pathlib import Path
import time

from experiments.native_modality_v11.study.guest import select
from experiments.native_modality_v11.study.oracle import run_probe
from .panel import GUEST, PRIMITIVES, SEQUENCES, answer, cases, sequence

BUDGETS = {"exec": (4096, 0), "wall": (0, 20000)}
# synth, guide, memory
PRIMARY = {"A": (0,0,2), "B": (2,0,2), "C": (2,1,2), "D": (2,1,4)}
MEMORY = {"fresh": (0,0,0), "exact": (0,0,1), "verified": (0,0,2),
          "hierarchy": (0,0,3), "guided": (2,1,4), "guided-fresh": (2,1,0)}


def jobs(budget):
    for i, ident in enumerate(cases()):
        for seed in range(3):
            methods = list(PRIMARY)[int(seed != 0):]
            j = (i + seed) % len(methods)
            for arm in methods[j:] + methods[:j]:
                yield dict(study="primary", ident=ident, arm=arm, seed=seed, budget=budget)
    for i, ident in enumerate(SEQUENCES):
        methods = list(MEMORY)
        for arm in methods[i:] + methods[:i]:
            yield dict(study="memory", ident=ident, arm=arm, seed=0, budget=budget)


def path(out, spec):
    return out / spec["budget"] / spec["study"] / "{ident}.{arm}.{seed}.json.gz".format(**spec)


def read(file):
    with gzip.open(file, "rt") as f:
        return json.load(f)


def write(file, record):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".partial.gz")
    with gzip.open(tmp, "wt", compresslevel=2) as f:
        json.dump(record, f, separators=(",", ":"))
    tmp.replace(file)


def one(lines, tag):
    found = select(lines, tag)
    assert len(found) == 1, (tag, lines[-8:])
    return found[0]


def ok(t, text):
    lines = t.request(text)
    assert one(lines, "DONE")[0] == 0, (text, lines[-8:])
    return lines


def config(t, settings, seed, budget, trace):
    mode, guide, memo = settings
    executions, ms = BUDGETS[budget]
    for cmd in (f"/synth {mode}", f"/memo {memo}", f"/guide {guide}", f"/seed {seed}",
                "/compact 1", "/ask 3", "/control 0", f"/trace {trace}",
                f"/limits {executions} {ms}"):
        ok(t, cmd)


def inspect(t):
    lines = ok(t, "/inspect")
    states = select(lines, "STATE")
    assert [s[0] for s in states] == list(range(4))
    return states, one(lines, "STORAGE")


def probe_slot(t, slot):
    ok(t, f"/use {slot}")
    mem = ok(t, "/memory")
    entry = one(mem, "MEMORY_OBJECT")
    assert entry[0] == slot
    allowed = bool(entry[-1])
    rows = select(mem, "OP_ROW")
    if allowed:
        assert rows, mem
    replies = []
    for p in GUEST if allowed else ():
        lines = t.request("/probe " + " ".join(map(str, p)))
        out = one(lines, "PROBE_RESULT")
        assert out[:6] == [slot, entry[2], *p] and out[6] in (0, 6)
        assert one(lines, "DONE")[4] == one(mem, "DONE")[4]
        replies.append(out[6:])
    return dict(slot=slot, entry=entry, rows=rows, probes=replies, pins=select(mem,"OP_PIN"),
                labels=select(mem,"CONSTRAINT")[:entry[3]], errors=select(mem,"COUNTEREXAMPLE"))


def dialogue(t, name, slot, goal, text):
    ok(t, f"/use {slot}")
    before, initial_store = inspect(t)
    off = len(t.transcript)
    lines = t.request(text)
    questions = []
    while (requested := select(lines, "QUESTION")):
        assert len(requested) == 1 and len(questions) < 3
        q = requested[0][1:]
        status, v = run_probe(lambda *args: answer(goal, *args), q)
        questions.append((q, [status, v]))
        lines = t.request("/answer " + ("overflow" if status else str(v)))
    if select(lines, "READY"):
        idx = one(lines, "READY")[0]
        assert inspect(t)[0] == before
        lines = t.request("/confirm")
        if select(lines, "INSTALL"):
            assert one(lines, "INSTALL")[2] == idx
    admitted = bool(select(lines, "INSTALL"))
    reused = bool(select(lines, "REUSE"))
    assert admitted + reused + bool(select(lines, "ABSTAIN")) == 1, lines[-9:]
    window = t.transcript[off:]
    after, store = inspect(t)
    if not admitted:
        assert after == before and store == initial_store
    else:
        assert after[slot][1] == before[slot][1] + 1
    # Holdout probes run after the transaction and cannot change LAST or draft labels.
    slots = range(4) if name in ("edit", "transfer") else [slot]
    tested = [probe_slot(t, s) for s in slots]
    return dict(stage=name, slot=slot, goal=goal, before=before, after=after,
                store=store, tested=tested, admitted=admitted, reused=reused,
                questions=questions, lines=[r["line"] for r in window if r["direction"] == "guest"],
                uart_ms=(window[-1]["ns"] - window[0]["ns"]) / 1e6)


def session(boot, spec, trace):
    from ..machine.transport import restore, save
    budget = spec["budget"]
    ident, arm = spec["ident"], spec["arm"]
    stages = []
    with boot() as t:
        ok(t, "/reset")
        assert not any(s[1] for s in inspect(t)[0])
        if spec["study"] == "primary":
            key, kind, prompt = cases()[ident]
            setup = ("square", "sub", "sum") if kind == "linked" else ("sum", "sub", "product")
            config(t, (0,0,0), 0, budget, trace)
            for s, leaf in enumerate(setup):
                stages.append(dialogue(t, "setup" + str(s), s, leaf, PRIMITIVES[leaf]))
            config(t, PRIMARY[arm], spec["seed"], budget, trace)
            stages.append(dialogue(t, "target", 3, key, prompt))
            return stages, None
        settings = MEMORY[arm]
        for i, stage in enumerate(sequence(ident)):
            if not i or not settings[-1]:
                if i:
                    ok(t, "/reset")
                    assert not any(s[1] for s in inspect(t)[0])
                config(t, settings, 0, budget, trace)
            stages.append(dialogue(t, *stage))
        # Cancel any unconfirmed draft before serializing committed objects.
        ok(t, "/cancel")
        blob = save(t)
    with boot() as t:
        receipt = restore(t, blob)
        assert one(receipt, "DONE")[0] == 0
        assert one(receipt, "RESTORED")[:2] == [stages[-1]["store"][1], len(blob)-4]
        recovered, store = inspect(t)
        restored = [probe_slot(t, s) for s in range(4)]
    return stages, dict(size=len(blob), digest=hashlib.sha256(blob).hexdigest(),
                        state=recovered, store=store, tested=restored)


class Tape:
    """Reconstruct every interaction from the original bidirectional UART receipt."""
    def __init__(self, record):
        self.events = record["serial"]
        self.transcript = [self.events[0]]
        assert self.events[0]["line"].startswith("REFLEX14 READY ")
        assert int(self.events[0]["line"].split()[2], 0) == record["cycles_per_ms"]

    def request(self, text):
        event = self.events[len(self.transcript)]
        assert event["direction"] == "human" and event["line"] == text, (event, text)
        self.transcript.append(event)
        rows = []
        while True:
            event = self.events[len(self.transcript)]
            assert event["direction"] == "guest"
            self.transcript.append(event)
            rows.append(event["line"])
            if rows[-1].startswith("DONE "):
                return rows


def unpack(record):
    boots = iter(record["boots"])

    @contextmanager
    def boot():
        t = Tape(next(boots))
        yield t
        assert t.transcript == t.events

    result = session(boot, record["spec"], record["trace"])
    assert next(boots, None) is None
    return result


# Ignore calibrated timings only. Include numerical proposals, complete replies,
# outcomes, native probes, commitments and serialized executable knowledge.
def comparable(record):
    stages, restart = unpack(record)
    for tx in stages:
        tx.pop("uart_ms")
        lines = tx.pop("lines")
        tx["evidence"] = [s for s in lines if s.split(" ", 1)[0] in {
            "GENERATE", "CANDIDATE", "ROW", "QUESTION", "READY", "INSTALL",
            "ABSTAIN", "REUSE", "ACTION_COUNTS", "BUDGET_WORK", "FINAL_WORK",
            "OP_RECHECK", "EDIT_REJECTED", "ORIGIN", "CONSTRUCTION"}]
    return stages, restart


def run(args):
    from ..machine.transport import Terminal
    assert __debug__, "run without Python optimization"
    if args.budget == "wall" and (args.step != 1 or args.replay):
        raise ValueError("wall trials require one serial run, no deterministic replays")
    assert 0 <= args.start < args.step
    with args.image.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    for i, spec in enumerate(jobs(args.budget)):
        if i % args.step != args.start:
            continue
        file = path(args.out, spec)
        if args.only and file.name.removesuffix(".json.gz") not in args.only:
            continue
        before = None
        if file.exists():
            before = read(file)
            assert before["image_sha256"] == digest and before["spec"] == spec and before["trace"] == args.trace
            if not args.replay:
                continue
        if args.replay and not before:
            raise FileNotFoundError(file)
        now = time.time_ns()
        record = dict(spec=spec, trace=args.trace, image_sha256=digest, start_ns=now, boots=[])

        @contextmanager
        def boot():
            with Terminal(args.image) as t:
                record["boots"].append(dict(boot_ns=t.boot_ns, cycles_per_ms=t.cycles_per_ms,
                                            command=t.command, pid=t.process.pid, serial=t.transcript))
                yield t

        try:
            session(boot, spec, args.trace)
            record["end_ns"] = time.time_ns()
            if args.replay:
                assert comparable(before) == comparable(record), ("execution divergence", spec)
            else:
                write(file, record)
        except BaseException as e:
            record["failure"] = repr(e)
            write(file.with_name(f"{file.name}.{now}.failed.gz"), record)
            raise
        print("replayed" if args.replay else "done", args.budget, file.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--budget", choices=BUDGETS, required=True)
    p.add_argument("--only", action="append", help="e.g. 01a.A.0 or parcel.guided.0")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--trace", type=int, choices=[0,1], default=0)
    p.add_argument("--replay", action="store_true")
    run(p.parse_args())
