"""Regrade the CPU evidence from the original observations, not the discussion text."""
import json
import math
import sys
from pathlib import Path

from .bench_report import summarize
from .materialize import CHANGED, HELD, TASKS
from .paired import checked, compare, records
from .reuse import FRESH


def acquisition(root):
    rows = records(root/"boat-D.tgz","D/")
    phases = {}
    for variant in ("autonomous","requested"):
        attempts = []
        for i in range(len(TASKS)):
            trial = rows[f"{variant}-{i}"]
            if trial["case"] != i or trial["requested"] != (variant == "requested"):
                raise ValueError("Wrong D case")
            turns = trial["turns"]
            attempts.append(dict(turns=len(turns), failure=trial.get("failure"),
                                 calls=sum(t["kind"]=="decision" for turn in turns for t in turn["trace"]),
                                 installed="installation" in trial))
        phases[variant] = attempts
    for variant in ("editor","linked"):
        rows = records(root/f"boat-{variant}.tgz",variant+"/")
        phases[variant] = []
        for i, (_,reference,_,changed) in enumerate(TASKS):
            case = rows[str(i)]
            if case["case"] != i:
                raise ValueError("Wrong editor case")
            metrics = {}
            for name, inputs, oracle in (("initial",HELD,reference),("change",CHANGED,changed)):
                if name not in case:
                    if name == "initial" or metrics["initial"]["passed"]:
                        raise ValueError("Missing authoring attempt")
                    continue
                entry = case[name]
                valid = False
                if entry.get("installed"):
                    outcome = entry["disconnected"]
                    valid = (outcome["inputs"] == list(inputs) and outcome["outputs"] == [oracle(x) for x in inputs]
                             and outcome["cold_equal"] and outcome["sentinel"] and outcome["calls"] == 0)
                if valid != entry.get("passed", False):
                    raise ValueError("Wrong held-out grade")
                metrics[name] = dict(passed=valid, calls=entry.get("calls"), failure=entry.get("failure"),
                                     construction_ms=entry.get("construction_ms"))
            phases[variant].append(metrics)
    return phases


def reuse(root):
    rows = records(root/"boat-reuse.tgz","reuse/")
    results = {}
    for key in ("1","2"):
        row = rows[key]
        oracle = TASKS[int(key)][1]
        offline = row["offline"]
        if (row["case"] != int(key) or offline["inputs"] != list(FRESH)
                or offline["outputs"] != [oracle(x) for x in FRESH] or offline["calls"]
                or not offline["cold_equal"] or not offline["sentinel"]):
            raise ValueError("Invalid archived offline replay")
        repeated = row["immediate"]
        if [step["input"] for step in repeated] != list(FRESH):
            raise ValueError("Immediate inputs differ")
        hits = sum(s.get("value") == oracle(s["input"]) for s in repeated)
        calls = sum(t["kind"] == "decision" for s in repeated for t in s["trace"])
        baseline_ms = sum(s["wall_ms"] for s in repeated)
        guest_ms = sum(offline["wall_ms"])
        saving = (baseline_ms-guest_ms)/len(FRESH)
        crossover = math.ceil(row["construction_ms"]/saving) if hits == len(FRESH) and saving > 0 else None
        if (hits,calls,crossover) != (row["matches"],row["calls"],row["break_even"]):
            raise ValueError("Wrong reuse summary")
        results[key] = dict(immediate_matches=hits, immediate_ms=baseline_ms,
                            immediate_calls=calls, offline_matches=len(FRESH),
                            offline_ms=guest_ms, offline_calls=0, break_even=crossover)
    return results


def report(root):
    result = compare(root)
    result["A_monitor_only"] = json.loads((Path(__file__).parent/"results/blank.json").read_bytes())
    result["D"] = acquisition(root)
    result["scoped_reuse"] = reuse(root)
    benchmark = summarize(checked(root/"boat-benchmark.jsonl"))
    if benchmark != json.loads(checked(root/"bench-summary.json").read_bytes()):
        raise ValueError("Wrong CPU measurements")
    result["benchmark_answers"] = sum(cell["answers"] for cell in benchmark["cells"])
    result["scope"] = "archived CPU evaluation and guest receipts, no fresh inference"
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable panel assertions")
    print(json.dumps(report(Path(sys.argv[1])),sort_keys=True))
