"""Verify replay artifacts, excluding nondeterministic wall times from equality."""
import hashlib
import json
import sys
from pathlib import Path

from .benchmark import quantile
from .panel.check import verify

BASE = Path(__file__).parent / "results"


def load(path):
    return json.loads(path.read_bytes())


def verify_run(d, commit):
    expected = load(BASE/"controls.json")
    assert expected["panel"] == verify()
    full = (d/"base/run/verification.json").exists()
    summary = {"commit":commit, "full_rebuild":full, "provider":"fixture and deterministic controls",
               "fresh_model_weights":False, "images":{}, "panel":expected["panel"]}
    for name, metadata in load(BASE/"images.json")["images"].items():
        with (d/"guest"/name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        assert digest == metadata["sha256"]
        summary["images"][name] = digest
    proof = load(d/"check/receipt.json")
    assert proof["lost_reply_revision"] == 7 and proof["intentional_repeat"] == 8
    assert proof["workers"] == [17,-21] and proof["rows"] == [["swale",-9]] and proof["result"] == -27
    summary["direct_guest"] = proof
    cycle = load(d/"cycle/fixture.json")
    summary["fixture_decisions"] = sum(x["kind"] == "decision" for x in cycle["trace"])
    assert summary["fixture_decisions"] == 44
    for pair in ("A-disabled","B-disabled","B-first","B-random"):
        panel, arm = pair.split("-")
        observed = load(d/f"control/{pair}.json")
        target = expected[panel][arm]
        assert observed["covered"] == observed["total"] == (24 if panel == "A" else 32)
        assert observed["passed"] == target["passed"] and observed["completed_calls"] == 0
        if panel == "B":
            assert observed["missed_effects"] == target["missed"]
            assert observed["unnecessary_effects"] == target["extra"] and observed["pairs"] == 0
        summary[pair] = observed["passed"]
    for policy in ("fifo","priority","edf","adaptive"):
        records = [load(path) for path in sorted((d/"control"/policy).glob("*.json"))]
        assert len(records) == 4 and all(len(r["completed"]) == 8 and r["calls"] == 0 for r in records)
        delays = [job["finish"]-job["release"] for r in records for job in r["completed"]
                  if job["category"] == "interactive"]
        actual = dict(p50=quantile(delays,.5), p95=quantile(delays,.95),
                      missed=sum(r["missed"] for r in records), max_wait=max(r["max_wait"] for r in records))
        assert all(expected["C"][policy][k] == v for k,v in actual.items())
        summary[policy] = actual
    trial = load(d/"materialize/check.json")
    for phase in ("before","after"):
        t = trial[phase]
        assert t["matches"] == expected["D"][phase]["correct"] and t["calls"] == 0
        assert t["cold_equal"] and t["sentinel"] and t["replay_correct"] == 0
    summary["human_graph"] = trial
    if full:
        prior = d/"guest/previous19/previous"
        for name, count in (("fixture",129), ("protection",57), ("context",30)):
            checks = load(prior/f"legacy/{name}.json")["checks"]
            assert len(checks) == count and all(c["passed"] for c in checks if isinstance(c, dict))
            summary[name] = count
        summary["firmware"] = load(prior/"legacy/firmware.json")
        summary["recovery_commits"] = load(prior/"flush/flush.json")["commits"]
        assert summary["recovery_commits"] == 60
    if (d/"film").exists():
        recorded = load(d/"film/recording.json")
        assert not recorded["errors"] and recorded["final"]["functions"][0]["result"] == -57
        assert len(recorded["checkpoints"]) == 10 and not recorded["checkpoints"][-1]["connected"]
        summary["browser"] = recorded["checkpoints"]
    (d/"verification.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print("Verified",commit,"full build" if full else "restored media only")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    verify_run(Path(sys.argv[1]), sys.argv[2])
