"""Verify archived event choices and recompute judgments without loading any weights."""
import argparse
import hashlib
import json
import math
import tarfile
from pathlib import Path

from .benchmark import quantile
from .panel.cases import b_cases
from .panel.check import verify
from .panel.judge import grade_events


def audit(archive: Path):
    root = archive.stem
    expected_hashes = {name: sha for sha,name in (
        line.split() for line in (Path(__file__).parent/"results/SHA256SUMS").read_text().splitlines())}
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hashes[archive.name]:
            raise ValueError("Wrong archive digest")
    passed = []
    times, service, overhead = [], [], []
    forced = reused = technical = 0
    suite = b_cases()
    with tarfile.open(archive, "r:gz") as store:
        def load(name):
            entry = store.getmember(name)
            if not entry.isfile() or entry.size > 2_000_000:
                raise ValueError("Not a case record")
            return json.loads(store.extractfile(entry).read())

        report = load(root+".json")
        if report["digest"] != verify() or report["covered"] != len(suite):
            raise ValueError("Wrong panel or coverage")
        for case in suite:
            row = load(root+"/"+case["id"]+".json")
            if (row["id"] != case["id"] or row["arm"] != "gs1"
                    or [row["arm"],row["variant"]] != report["condition"]):
                raise ValueError("Case identity mismatch")
            for d in row["trace"]:
                if d["kind"] != "decision":
                    continue
                p = d["probabilities"]
                menu = d["alternatives"]
                if (len(p) != len(menu) or len(p) != len(d["labels"]) or len(set(menu)) != len(menu)
                        or any(not 0 <= x <= 1 for x in p) or not math.isclose(sum(p),1)
                        or d["selected"] != menu[p.index(max(p))]):
                    raise ValueError("Invalid recorded decision")
                forced += int(len(p)==1)
                times.append(d["elapsed_ms"])
                service.append(d["service_ms"])
                overhead.append(d["elapsed_ms"]-d["service_ms"])
                reused += int(d["reused"]>0)
            if "error" in row:
                technical += 1
            elif grade_events(case,row["observed"]):
                passed.append(case["id"])
        if (report["passed"] != len(passed) or report["successes"] != passed
                or report["completed_calls"] != len(times)):
            raise ValueError("Recorded scores disagree")
        return dict(report, forced=forced, technical=technical, cache_hits=reused,
                    service_ms=[quantile(service,q) for q in (.5,.95)],
                    roundtrip_ms=[quantile(times,q) for q in (.5,.95)],
                    residual_ms=[quantile(overhead,q) for q in (.5,.95)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archives", type=Path, nargs="+")
    opts = parser.parse_args()
    for arm in opts.archives:
        print(json.dumps(audit(arm),sort_keys=True))
