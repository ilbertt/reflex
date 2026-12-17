"""Regrade the archived B contrasts and reconstruct C service gaps without a model."""
import hashlib
import json
import random
import sys
import tarfile
from pathlib import Path

from .benchmark import quantile
from .panel.cases import b_cases
from .panel.check import verify
from .panel.judge import grade_events
from .rescore import audit

RESULTS = Path(__file__).parent / "results"


def checked(path):
    hashes = {name: digest for digest, name in
              (line.split() for line in (RESULTS/"SHA256SUMS").read_text().splitlines())}
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != hashes[path.name]:
            raise ValueError(f"Incorrect digest: {path.name}")
    return path


def records(path, prefix):
    with tarfile.open(checked(path), "r:gz") as store:
        return {entry.name.removeprefix(prefix)[:-5]: json.load(store.extractfile(entry))
                for entry in store if entry.isfile() and entry.name.startswith(prefix)
                and entry.name.endswith(".json") and entry.size < 2_000_000}


def events(root):
    suite = b_cases()
    arms = {}
    for mode in ("normal", "handles", "order", "mask", "shuffle"):
        stem = "mac-gs1-"+mode
        path = root/(stem+".tgz")
        if audit(path)["condition"] != ["gs1", mode]:
            raise ValueError("Wrong arm")
        arms[mode] = records(path, stem+"/")
    arms["boat"] = records(root/"boat-B.tgz", "B/")
    for mode in ("disabled", "first", "random"):
        rows = arms[mode] = records(root/"ab-control.tgz", "ab/B-"+mode+"/")
        rng = random.Random(2601)
        for case in suite:
            row = rows[case["id"]]
            if row["arm"] != mode or row["id"] != case["id"]:
                raise ValueError("Wrong control")
            choices = [d for d in row["trace"] if d["kind"] == "decision"]
            if mode == "disabled" and choices:
                raise ValueError("Disabled arm made a selection")
            for d in choices:
                menu = d["alternatives"]
                expected = rng.choice(menu) if mode == "random" else menu[0]
                if d["selected"] != expected or mode == "first" and expected != 90:
                    raise ValueError("Control disagrees with recorded menu")
    result = {}
    for mode, rows in arms.items():
        hits = {c["id"] for c in suite if grade_events(c, rows[c["id"]]["observed"])}
        if mode == "normal":
            reference = hits
        result[mode] = dict(successes=sorted(hits), normal_only=sorted(reference-hits),
                            variant_only=sorted(hits-reference), changed_trajectories=sum(
                                row["observed"] != arms["normal"][key]["observed"]
                                for key, row in rows.items()))
    repeat = json.loads(checked(root/"boat-B.json").read_bytes())
    if repeat["digest"] != verify() or repeat["successes"] != result["boat"]["successes"]:
        raise ValueError("Wrong repeat key or grade")
    timings, overheads = [], []
    same = 0
    for case in suite:
        key = case["id"]
        rows = [arms[arm][key] for arm in ("normal","boat")]
        decisions = [[d for d in row["trace"] if d["kind"] == "decision"] for row in rows]
        for i, decision in enumerate(decisions[1]):
            menu, probs = decision["alternatives"], decision["probabilities"]
            if (len(menu) != len(probs) or abs(sum(probs)-1) > 1e-6
                    or menu[probs.index(max(probs))] != decision["selected"]):
                raise ValueError("Invalid repeat score")
            timings.append(decision["service_ms"])
            overheads.append(decision["elapsed_ms"]-decision["service_ms"])
            same += int(i < len(decisions[0]) and all(decisions[0][i][k] == decision[k]
                        for k in ("prompt","alternatives","labels","selected")))
    if len(timings) != repeat["completed_calls"]:
        raise ValueError("Repeat coverage mismatch")
    result["boat"].update(calls=len(timings), identical_choices=same,
                          service_ms=[quantile(timings,q) for q in (.5,.95)],
                          residual_ms=[quantile(overheads,q) for q in (.5,.95)])
    result["within_pair"] = paired_swaps(suite, arms["boat"])
    return result


def paired_swaps(suite, rows):
    """Regrade each opposite-side trajectory, never call it new inference."""
    groups = {}
    for a,b in zip(suite[::2], suite[1::2], strict=True):
        x,y = a["public"],b["public"]
        dimension = "objective" if x["initial"] == y["initial"] else "state"
        if (x["events"] != y["events"] or (x["objective"] == y["objective"]) != (dimension == "state")):
            raise ValueError("Not a single-factor pair")
        group = groups.setdefault(dimension, dict(original=[], swapped=[], both=[], changed=[], cases=0))
        group["cases"] += 2
        left, right = rows[a["id"]]["observed"], rows[b["id"]]["observed"]
        if left != right:
            group["changed"].append(a["id"][:-1])
        if grade_events(a,left) and grade_events(b,right):
            group["both"].append(a["id"][:-1])
        for case, own, other in ((a,left,right),(b,right,left)):
            if grade_events(case,own):
                group["original"].append(case["id"])
            if grade_events(case,other):
                group["swapped"].append(case["id"])
    return groups


def scheduling(runs):
    if set(runs) != {"0-0", "0-1", "1-0", "1-1"}:
        raise ValueError("Missing or repeated workload")
    jobs = []
    longest = 0
    switches = []
    for key, run in runs.items():
        grants = run["grants"]
        if key != f'{run["order"]}-{run["variation"]}' or run["unfinished"]:
            raise ValueError("Expected complete workloads")
        if any(g["granted"] and not g["capacity"] for g in grants):
            raise ValueError("Grant during blackout")
        jobs.extend(run["completed"])
        # Consume grant timestamps in FIFO order within each worker, including
        # time from release to first grant and slots with unavailable capacity.
        for handle in (201, 202):
            times = [g["slot"] for g in grants if g["granted"] == handle]
            for job in run["completed"]:
                if job["handle"] != handle:
                    continue
                ticks, times = times[:job["cost"]], times[job["cost"]:]
                if (len(ticks) != job["cost"] or ticks[0] < job["release"]
                        or ticks[-1]+1 != job["finish"]
                        or job["value"] != job["start"]+job["cost"]*job["step"]):
                    raise ValueError("Inconsistent guest completion")
                longest = max(longest, ticks[0]-job["release"],
                              *(b-a-1 for a,b in zip(ticks,ticks[1:])))
            if times:
                raise ValueError("Unused grant")
    for variation in (0, 1):
        a, b = (runs[f"{order}-{variation}"]["grants"] for order in (0, 1))
        # Only the first divergent grant has an identical preceding schedule.
        for x,y in zip(a,b):
            if x["granted"] == y["granted"]:
                continue
            if (x["eligible"] == y["eligible"] and len(x["eligible"]) == 2
                    and x["preference"] != y["preference"]):
                switches.append([variation, x["slot"], x["granted"], y["granted"]])
            break
    delays = [j["finish"]-j["release"] for j in jobs if j["category"] == "interactive"]
    def total(field):
        return sum(r[field] for r in runs.values())
    return dict(jobs=len(jobs), slots=total("slots"), idle=total("voluntary_idle"),
                max_gap=longest, calls=total("calls"), elapsed_s=round(total("elapsed_s"),3),
                inference_s=round(total("inference_ms")/1000,3),
                missed=sum(j["finish"] > j["deadline"] for j in jobs),
                interactive_slots=[quantile(delays, q) for q in (.5,.95)], switches=switches)


def compare(root):
    timer = json.loads((RESULTS/"timer.json").read_text())
    live = json.loads(checked(root/timer["archive"]).read_bytes())
    decisions = [d for d in live["trace"][:live["direct_begin"]] if d["kind"] == "decision"]
    probabilities = [d["probabilities"][d["alternatives"].index(d["selected"])] for d in decisions]
    if live["events"] != timer["events"] or probabilities != sum(timer["selected_probabilities"], []):
        raise ValueError("Timer extract differs from archive")
    controls = {name: scheduling(records(root/"c-control.tgz",f"c/{name}/"))
                for name in ("fifo", "priority", "edf", "adaptive")}
    controls["gs1"] = scheduling(records(root/"boat-C.tgz","C/"))
    return dict(panel=verify(), B=events(root), C=controls)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable panel assertions")
    print(json.dumps(compare(Path(sys.argv[1])), sort_keys=True))
