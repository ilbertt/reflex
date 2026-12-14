"""Fresh disconnected guest trials. Replay re-derives every command and score from serial events."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from experiments.native_modality_v11.study.oracle import run_probe
from experiments.native_modality_v14.machine.transport import Terminal, restore, save
from experiments.native_modality_v14.study.guest import ok, one, select
from experiments.native_modality_v14.study.panel import PRIMITIVES
from .oracle import GOALS, PLANS, apply, interventions, signature, step, validate

ARMS = ("v14", "deterministic", "neural", "fresh", "memory", "oracle", "exact", "interactive_det")
LEAVES = [PRIMITIVES[k] for k in ("sum", "sub", "product")]


def config(t, setup):
    for line in ("/reset", "/compact 1", "/guide 1", "/seed 0", "/ask 3", "/limits 4096 0",
                 "/synth 0" if setup else "/synth 2", "/memo 0" if setup else "/memo 4"):
        ok(t, line)


def elapsed(t, i):
    return round((t.transcript[-1]["ns"] - t.transcript[i]["ns"]) / 1e6, 4)


def scalar(t, slot, text, fn):
    """Call the intact v14 synthesizer. Questions lack a third column, held at 1."""
    before = one(ok(t, f"/use {slot}"), "DONE")[4]
    i = len(t.transcript)
    lines = t.request(text)
    questions = 0
    while select(lines, "QUESTION"):
        questions += 1
        assert questions <= 3
        q = one(lines, "QUESTION")[1:]
        try:
            status, value = run_probe(lambda x,y,acc,last: fn(x,y,acc), q)
            assert not status
            answer = str(value)
        except OverflowError:
            answer = "overflow"
        lines = t.request("/answer " + answer)
    if select(lines, "READY"):
        lines = t.request("/confirm")
    installed = bool(select(lines, "INSTALL"))
    assert installed != bool(select(lines, "ABSTAIN")), lines[-8:]
    # DONE field 4 is foundation-prefill only. GENERATE fields 3 and 4
    # count compact and foundation passes. Scorer calls are separate.
    guest = [r["line"] for r in t.transcript[i:] if r["direction"] == "guest"]
    compact = sum(g[3] for g in select(guest,"GENERATE"))
    foundation = one(lines,"DONE")[4]-before
    assert foundation == sum(g[4] for g in select(guest,"GENERATE"))
    scores = one(lines,"ACTION_COUNTS")[0]
    return dict(installed=installed, answers=questions, protected_calls=one(lines, "BUDGET_WORK")[0],
                forwards=compact+foundation, foundation=foundation, compact=compact,
                policy_scores=scores, ms=elapsed(t, i))


def probe(t, a, b, acc):
    return one(t.request(f"/probe {a} {b} {acc} 0"), "PROBE_RESULT")[6:]


def verify_leaves(t):
    for slot in range(3):
        ok(t, f"/use {slot}")
        assert one(ok(t, "/memory"), "MEMORY_OBJECT")[-1]
        for x,y in [(2,3), (-7,4), (0,-2), (43,0), (2147483647,3), (-2147483648,1)]:
            try:
                want = [0, apply(slot,x,y)]
            except OverflowError:
                want = [6,0]
            assert probe(t,x,y,17) == want


def acquire(t):
    config(t, True)
    work = []
    for slot, prompt in enumerate(LEAVES):
        item = scalar(t, slot, prompt, lambda x,y,a: apply(slot,x,y))
        assert item["installed"], item
        work.append(item)
    verify_leaves(t)
    return save(t), work


def stats(t):
    values = one(ok(t,"/stats"), "STATS15")
    assert len(values) == 5
    return dict(zip(("forwards","protected_calls","answers","reuse_calls","memory_bytes"), values))


def plan(t, mode, text, target):
    before = stats(t)
    cmd = "/oracle " + " ".join(map(str, target)) if mode == 5 else "/plan " + text
    i = len(t.transcript)
    lines = t.request(cmd)
    proposals = select(lines, "PROPOSE")
    proposals += select(lines, "ALT15")
    objects = select(lines, "OBJECT15")
    questions = 0
    while select(lines, "ASK15"):
        questions += 1
        assert questions <= 3
        a,b,c,acc = one(lines,"ASK15")
        lines = t.request(f"/reply {step(target, (a,b,c), acc)}")
        proposals += select(lines, "PROPOSE")
    offer = select(lines, "OFFER")
    views = select(lines, "VIEW15")
    if offer:
        assert len(offer) == 1
        lines = t.request("/keep")
    installed = bool(select(lines,"LIVE"))
    assert installed != any(l.split()[0:1] == ["PASS15"] for l in lines), lines[-8:]
    ms = elapsed(t, i)
    chosen = one(lines, "LIVE") if installed else None
    if offer and installed:
        assert chosen == offer[0]
    assert all(p in PLANS for p in proposals + ([chosen] if installed else []))
    costs = stats(t)
    for k in costs:
        if k != "memory_bytes":
            costs[k] -= before[k]
            assert costs[k] >= 0
    assert costs["answers"] == questions
    return dict(installed=installed, proposed=proposals, selected=chosen, ms=ms,
                objects=objects, views=views,
                initial_bytes=before["memory_bytes"], **costs)


def judge(t, mode, g, record):
    """Score only after install. Holdout results and diagnostics cannot drive repair."""
    target = g["plan"]
    expected = signature(target, g["tables"])
    record.update(status="abstain", tested=0)
    if record.get("proposed"):
        first = record["proposed"][0]
        record["first_correct"] = signature(first, g["tables"]) == expected
        record["interventions"] = interventions(first, g)
    if not record["installed"]:
        return
    got = []
    if mode:
        before = stats(t)["forwards"]
    for table in g["tables"]:
        acc = 0
        for a,b,c in table:
            if mode:
                rc,v = one(t.request(f"/score {a} {b} {c} {acc}"), "OUT15")
            else:
                rc,v = probe(t, a, b, acc)
            record["tested"] += 1
            if rc:
                acc = None
                break
            acc = v
        got.append(acc)
    record.update(observed=got, status="correct" if got == expected else "wrong")
    if mode:
        assert stats(t)["forwards"] == before
        record["consistent"] = got == signature(record["selected"], g["tables"])


def session(t, mode, blob):
    config(t, False)
    start = len(t.transcript)
    if mode != 3:
        assert one(restore(t, blob), "RESTORED")[0] == 3
        restore_ms = elapsed(t, start)
        verify_leaves(t)
    else:
        restore_ms = None
    ok(t, "/table 0 1 1 1")
    rows = []
    for wording in range(2):
        for goal in GOALS:
            prompt, target = goal["prompts"][wording], goal["plan"]
            if mode:
                ok(t, f"/mode {mode}")
                result = plan(t, mode, prompt, target)
            else:
                result = scalar(t, 3, "/replace " + prompt, lambda x,y,a: step(target, (x,y,1), a))
            judge(t, mode, goal, result)
            if mode == 6 and result["installed"]:
                repeat = plan(t, mode, prompt, target)
                judge(t, mode, goal, repeat)
                result["repeat"] = repeat
            result.update(id=goal["id"], wording=wording, domain=goal["domain"])
            rows.append(result)
    if mode != 3:
        verify_leaves(t)
    return dict(restore_ms=restore_ms, rows=rows)


class Replay:
    """Check all UART directions, inputs, outputs, ordering and complete consumption."""
    def __init__(self, path):
        with gzip.open(path, "rt") as f:
            self.data = json.load(f)
        self.transcript = self.data[:1]
        assert self.transcript[0]["direction"] == "guest"
        assert " READY " in self.transcript[0]["line"]

    def request(self, text):
        i = len(self.transcript)
        first = self.data[i]
        assert first["direction"] == "human" and first["line"] == text, (i, text, first)
        self.transcript.append(first)
        lines = []
        while True:
            row = self.data[len(self.transcript)]
            assert row["direction"] == "guest"
            self.transcript.append(row)
            lines.append(row["line"])
            if row["line"].startswith("DONE "):
                return lines


def run(image, out, replay=False):
    from .report import summarize
    validate()
    out.mkdir(exist_ok=True, parents=True)

    def invoke(arm, job):
        path = out / (arm + ".json.gz")
        if replay:
            t = Replay(path)
            result = job(t)
            assert t.transcript == t.data
        else:
            with Terminal(image) as t:
                try:
                    result = job(t)
                finally:
                    with gzip.open(path, "wt", compresslevel=3) as f:
                        json.dump(t.transcript, f, separators=(",",":"))
        return result

    blob, work = invoke("acquire", acquire)
    checkpoint = out / "leaves.bin"
    if replay:
        assert blob == checkpoint.read_bytes()
    else:
        checkpoint.write_bytes(blob)
    sessions = {}
    for mode, name in enumerate(ARMS):
        sessions[name] = invoke(name, lambda t: session(t, mode, blob))
        print(name, sum(r["status"] == "correct" for r in sessions[name]["rows"]), flush=True)
    raw = dict(acquisition=work, checkpoint_bytes=len(blob), checkpoint_sha256=hashlib.sha256(blob).hexdigest(),
               sessions=sessions)
    for name,data in [("trials",raw), ("metrics",summarize(raw))]:
        dest = out / (name + ".json")
        if replay:
            assert json.loads(dest.read_text()) == data, name
        else:
            dest.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--replay", action="store_true", help="recompute from saved serial traces, ignoring image")
    args = p.parse_args()
    run(args.image, args.out, args.replay)
