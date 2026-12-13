"""Regenerate v14 research metrics from the full immutable UART panel."""
import argparse
from collections import Counter
import itertools
import json
import math
from pathlib import Path
from statistics import median

from .guest import PRIMARY, MEMORY, BUDGETS, jobs, path, read, write
from .verifier import verify


def interval(k,n):
    if not n:
        return None
    z = 1.959963984540054
    p = k / n
    center = p + z*z/(2*n)
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return [max(0,(center-radius)/(1+z*z/n)), min(1,(center+radius)/(1+z*z/n))]


def paired(left, right, stage, field):
    def keyed(rows):
        by_id = {(r["ident"],r["seed"]):r["stages"][stage][field] for r in rows}
        assert len(rows) == len(by_id)
        return by_id
    a,b = keyed(left),keyed(right)
    assert a.keys() == b.keys() and a
    delta = Counter()
    wins,losses = [],[]
    for ident,seed in sorted(a):
        u,v = a[ident,seed],b[ident,seed]
        group = ident[:2] if stage == "target" else ident
        delta[group] += int(u)-int(v)
        if u != v:
            (wins if u else losses).append(f"{ident}.{seed}")
    values = list(delta.values())
    observed = abs(sum(values))
    extreme = sum(abs(sum(d*s for d,s in zip(values,signs))) >= observed
                  for signs in itertools.product((-1,1),repeat=len(values)))
    return dict(n=len(a), left=sum(a.values()), right=sum(b.values()),
                difference=sum(values)/len(a), left_only=wins, right_only=losses,
                cluster_differences=dict(delta), exact_p=extreme/(2**len(values)))


def holm(tests):
    ordered = sorted(tests,key=lambda t:t["exact_p"])
    bound = 0
    for i,test in enumerate(ordered):
        bound = max(bound,min(1,(len(ordered)-i)*test["exact_p"]))
        test["holm_p"] = bound


def totals(costs):
    return {k:sum(c[k] for c in costs) for k in costs[0]}


def summarize(stages):
    count = lambda k: sum(s[k] for s in stages)
    n = len(stages)
    good = count("correct")
    committed = count("installed")+count("reused")
    costs = [s["cost"] for s in stages]
    result = dict(n=n,correct=good, correct_wilson95=interval(good,n), installed=count("installed"),
        reused=count("reused"), wrong=count("wrong"), abstained=count("abstained"),
        precision=good/committed if committed else None, precision_wilson95=interval(good,committed),
        initial=count("initial"), exposed=count("exposed"), behavioral_exposure=count("behavioral_exposure"),
        covered_but_missed=sum(s["exposed"] and not s["correct"] for s in stages),
        reused_two_correct=sum(s["both_leaves"] and s["correct"] for s in stages),
        prior_match=sum(bool(s["prior_matches"]) for s in stages),
        correct_sources=dict(Counter(str(s["source"]) for s in stages if s["correct"])),
        total=totals(costs), median_active_ms=median(c["active_ms"] for c in costs),
        median_executions=median(c["executions"] for c in costs),
        code_bytes=sum(s["storage"]["code_bytes"] for s in stages),
        slots=sum(s["storage"]["slots"] for s in stages))
    if "end_to_end" in stages[0]:
        full = count("end_to_end")
        result.update(end_to_end=full, end_to_end_wilson95=interval(full,n))
    return result


def primary(rows):
    by_arm = {a:[r for r in rows if r["arm"] == a] for a in PRIMARY}
    def group(part):
        stages = [r["stages"]["target"] for r in part]
        return dict(n=len(stages), correct=sum(s["correct"] for s in stages),
                    end_to_end=sum(s["end_to_end"] for s in stages),
                    exposed=sum(s["exposed"] for s in stages),
                    wrong=sum(s["wrong"] for s in stages))
    summaries = {}
    for a,items in by_arm.items():
        targets = [r["stages"]["target"] for r in items]
        setups = [[r["stages"]["setup"+str(i)] for r in items] for i in range(3)]
        all_stages = [s for r in items for s in r["stages"].values()]
        summaries[a] = dict(target=summarize(targets),
            by_wording={w:group([r for r in items if r["ident"].endswith(w)]) for w in "ab"},
            by_seed={str(seed):group([r for r in items if r["seed"] == seed])
                     for seed in sorted({r["seed"] for r in items})},
            setup_complete=sum(s["setup_ok"] for s in targets),
            setup_correct_by_slot=[sum(s["correct"] for s in col) for col in setups],
            setup_wrong_by_slot=[sum(s["wrong"] for s in col) for col in setups],
            setup_total=totals([s["cost"] for col in setups for s in col]),
            end_to_end_cost=totals([s["cost"] for s in all_stages]))
    oracle = {}
    for seed in range(3):
        part = [r for r in rows if r["seed"] == seed]
        ids = sorted({r["ident"] for r in part})
        opportunities = [[r["stages"]["target"] for r in part if r["ident"] == i] for i in ids]
        oracle[str(seed)] = dict(n=len(ids), arms=sorted({r["arm"] for r in part}),
            initial=sum(any(t["initial"] for t in options) for options in opportunities),
            exposed=sum(any(t["exposed"] for t in options) for options in opportunities),
            full_exposed=sum(any(t["setup_ok"] and t["exposed"] for t in options) for options in opportunities),
            never_covered=[ident for ident,options in zip(ids,opportunities) if not any(t["exposed"] for t in options)])
    contrasts = {}
    for a,b in (("C","B"),("D","C"),("C","A"),("D","A")):
        subset = [r for r in by_arm[a] if b != "A" or r["seed"] == 0]
        contrasts[a+"-"+b] = {field:paired(subset,by_arm[b],"target",field)
                               for field in ("end_to_end","correct","exposed")}
    return dict(arms=summaries, E_union=oracle, contrasts=contrasts)


def longitudinal(rows):
    by_arm = {a:[r for r in rows if r["arm"] == a] for a in MEMORY}
    summaries = {}
    for a,items in by_arm.items():
        stats = {k:summarize([r["stages"][k] for r in items]) for k in items[0]["stages"]}
        retested = []
        originally_good = []
        for r in items:
            stages = r["stages"]
            after = stages["transfer"]["retests"]
            prior = ("inner","edit" if stages["edit"]["installed"] else "outer","repeat")
            for slot,stage in enumerate(prior):
                if slot in after:
                    retested.append(after[slot]["correct"])
                    if stages[stage]["correct"]:
                        originally_good.append(after[slot]["correct"])
        summaries[a] = dict(stages=stats,
            sequence_cost=totals([s["cost"] for r in items for s in r["stages"].values()]),
            edit_rejections=sum(r["stages"]["edit"]["rejected"] for r in items),
            dependent_rechecks=sum(len(r["stages"]["edit"]["rechecks"]) for r in items),
            end_regression=dict(tested=len(retested),correct=sum(retested),
                 initially_correct=len(originally_good),lost=len(originally_good)-sum(originally_good)),
            restarts=len(items),retained=sum(r["restart"]["objects"] for r in items),
            restored_probes=sum(r["restart"]["probes"] for r in items),
            snapshot_bytes=sorted({r["restart"]["bytes"] for r in items}))
    contrasts = {}
    for a,b in (("guided","guided-fresh"),("hierarchy","fresh"),("hierarchy","verified"),
                ("guided","hierarchy"),("exact","fresh"),("verified","exact")):
        contrasts[a+" vs "+b] = {phase:paired(by_arm[a],by_arm[b],phase,"correct")
                                  for phase in ("final","transfer")}
    return dict(arms=summaries,contrasts=contrasts)


def report(out, detail=None):
    if not __debug__:
        raise RuntimeError("verification requires assertions enabled")
    result = {}
    images,records,tests = set(),[],[]
    for budget in BUDGETS:
        verified,intervals = [],[]
        for spec in jobs(budget):
            file = path(out,spec)
            try:
                raw = read(file)
                assert raw["spec"] == spec and raw["trace"] == 0
                images.add(raw["image_sha256"])
                intervals.append((raw["start_ns"],raw["end_ns"]))
                assert raw["end_ns"] > raw["start_ns"]
                verified.append(verify(raw))
            except Exception:
                print("Verification failed",file,flush=True)
                raise
        if budget == "wall":
            ordered = sorted(intervals)
            assert all(i[1] <= j[0] for i,j in zip(ordered,ordered[1:])), "overlapping wall trials"
        discovery = primary([r for r in verified if r["study"] == "primary"])
        memory = longitudinal([r for r in verified if r["study"] == "memory"])
        tests.extend([discovery["contrasts"]["C-B"]["end_to_end"],
                      memory["contrasts"]["guided vs guided-fresh"]["final"]])
        stages = [s for r in verified for s in r["stages"].values()]
        result[budget] = dict(discovery=discovery, memory=memory,
            integrity=dict(sessions=len(verified), transactions=len(stages),
                cold_boot_median_ms=median(r["boot_ms"] for r in verified),
                checked_observations=sum(s["checked"] for s in stages),
                guest_probes=sum(t["guest_probes"] for s in stages for t in s["retests"].values()),
                clock_flags=sum(s["cost"]["clock_flags"] for s in stages),
                overruns=sum(s["cost"]["overshoot_ms"]>0 for s in stages),
                candidate_graphs=sum(s["cost"]["candidates"] for s in stages)))
        records.extend(verified)
    holm(tests)
    assert len(images) == 1
    result.update(image_sha256=images.pop(), failed_attempts=sorted(str(p.relative_to(out)) for p in out.rglob("*.failed.gz")))
    if detail:
        write(detail,records)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--metrics",type=Path,required=True)
    p.add_argument("--detail",type=Path,help="optional .json.gz per-case audit outside Git")
    args = p.parse_args()
    result = report(args.out,args.detail)
    args.metrics.parent.mkdir(parents=True,exist_ok=True)
    args.metrics.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    for budget in BUDGETS:
        print(budget,result[budget]["integrity"])
