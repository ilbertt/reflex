"""Measure guest work from serial receipts, keeping source inference, repairs and checks separate."""
from collections import Counter
import statistics
from ..study.cohorts import all_cases
from .witnesses import load

def messages(events,tag):
    return [list(map(int,e["line"].split()[1:])) for e in events
            if e["direction"]=="guest" and e["line"].startswith(tag+" ")]

def count(records):
    rows=[];total=Counter();per_source=Counter()
    for rec in records:
        events=rec["serial"];tx=rec["tx"];scale=rec["tsc_per_ms"]
        waves=messages(events,"GENERATE");constructor=messages(events,"CONSTRUCTION")
        searches=messages(events,"SEARCH");work=messages(events,"DISCOVERY_WORK")
        gp=messages(events,"GEN_WORK");final=messages(events,"FINAL_WORK")
        # Cumulative trial ticks overlap generation when proposals are tried against user answers.
        # Report them separately and never add them to estimate total CPU time.
        durations=messages(events,"GEN_TICKS");trials=messages(events,"CUMULATIVE_TRIAL_TICKS")+messages(events,"FINAL_TRIAL_TICKS")
        row=dict(compact_forwards=sum(w[3] for w in waves),qwen_forwards=sum(w[4] for w in waves),
                 qwen_tokens=sum(w[5] for w in waves),guest_proposals_admitted=len(tx["candidates"]),
                 model_internal_checks=sum(w[0] for w in gp),model_internal_edit_attempts=sum(w[1] for w in gp),
                 structural_construction_attempts=sum(w[2] for w in constructor),
                 structural_valid_proposals=sum(w[3] for w in constructor),structural_validation_probes=sum(w[4] for w in constructor),
                 maximum_construction_attempts=max((w[2] for w in constructor),default=0),
                 maximum_structural_validation_probes=max((w[4] for w in constructor),default=0),
                 search_points=sum(w[0] for w in searches),search_candidate_callbacks=sum(w[1] for w in searches),
                 observed_callbacks_highwater=max([w[2] for w in work]+[w[1] for w in final]+[0]),
                 timed_head_generation_ms=sum(w[0] for w in messages(events,"HEAD_TICKS"))/scale,
                 generation_ms=sum(w[0] for w in durations)/scale,protected_check_ms=max((w[0] for w in trials),default=0)/scale,
                 wall_ms=1000*tx["seconds"],questions=len(tx["questions"]))
        assert len(waves)<=2 and len(tx["questions"])<=3 and len(tx["candidates"])<=48
        if rec["mode"]==6:assert row["compact_forwards"]==row["qwen_forwards"]==0
        if rec["mode"]>=2:
            assert row["maximum_construction_attempts"]<=768 and row["maximum_structural_validation_probes"]<=2304
            assert row["observed_callbacks_highwater"]<=10000
        assert all(w[0]<=32 for w in searches)
        per_source.update(str(c["source"]) for c in tx["candidates"].values())
        rows.append(row);total.update(row)
    return dict(n=len(rows),sums={k:v for k,v in total.items() if not k.startswith("maximum_")},
                maxima={k:max(r[k] for r in rows) for k in ("maximum_construction_attempts","maximum_structural_validation_probes","observed_callbacks_highwater","questions")},
                admitted_by_source=dict(per_source),median_ms={k:statistics.median(r[k] for r in rows) for k in ("generation_ms","timed_head_generation_ms","protected_check_ms","wall_ms")})

def analyze(root):
    return {f"{cohort}/{m}":count([load(root/str(m)/(c["id"]+".json.gz"))
            for c in all_cases() if c["cohort"]==cohort]) for cohort in ("primary","transfer") for m in range(7)}
