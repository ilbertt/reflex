"""Measure pairwise discrimination by the actual guest search on frozen historical pools."""
import argparse
from collections import Counter
import ctypes as C
from itertools import combinations
import json
from math import log2
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

from experiments.native_modality_v10.bench.panel import cases
from experiments.native_modality_v10.learn.oracle import MAX, MIN, value
from experiments.native_modality_v10.learn.study import load, write
from experiments.native_modality_v11.search import native

BUDGETS = (1, 5, 16, 32, 64)
METHODS = ("random", "boundary", "best")
class Result(C.Structure):
    _fields_ = [("status", C.c_int), ("value", C.c_int)]
Observe = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_int, C.POINTER(native.Probe), C.POINTER(Result))


def outcome(rows, probe, callee):
    x, y, acc, last, kind, after = probe
    first = value(rows, x, y, acc, last, callee)
    if first is None or kind == 0:
        return first
    return value(rows, after, y, first if kind == 1 else acc, first if kind == 2 else last, callee)


def probe_tuple(probe):
    return tuple(getattr(probe, k) for k, _ in native.Probe._fields_)


def trace_search(programs, method, callee):
    """Instrument the public callback API, then verify every prefix against the C executor."""
    counts = len(programs)
    candidate_array = (native.Candidate * counts)()
    for i, rows in enumerate(programs):
        candidate_array[i].p = native.program(rows)
    ids = (C.c_int * counts)(*range(counts))
    observations = {}
    raised = []

    @Observe
    def trial(_context, i, qptr, result):
        try:
            q = probe_tuple(qptr.contents)
            out = outcome(programs[i], q, callee)
            observations.setdefault(q, []).append(out)
            status = 6 if out is None else 0
            result[0] = Result(status, 0 if out is None else out)
            return 0
        except Exception as exc:
            raised.append(exc)
            return -1

    engine = native.library().v11_choose
    engine.argtypes = [C.POINTER(native.Candidate), C.c_int, C.POINTER(C.c_int), C.c_int, C.c_int,
                       C.c_int, C.POINTER(native.Probe), C.c_int, Observe, C.c_void_p,
                       C.POINTER(native.Probe), C.POINTER(native.Stats)]
    probe, stats = native.Probe(), native.Stats()
    status = engine(candidate_array, counts, ids, counts, method, 64, None, 0, trial, None,
                    C.byref(probe), C.byref(stats))
    if raised:
        raise raised[0]
    assert status >= 0 and len(observations) == stats.probes == 64
    assert all(len(vector) == counts for vector in observations.values())
    return list(observations.items())


def independent_grid():
    rng = random.Random(376092)
    bounds = [MIN, MIN+1, -1073741824, -65536, -46341, -46340, -1, 0, 1, 46340, 46341,
              65536, 1073741824, MAX-1, MAX]
    result = []
    for i in range(512):
        if i % 4 == 0:
            fields = rng.choices(bounds, k=5)
        elif i % 4 == 1:
            fields = [rng.randint(-64, 64) for _ in range(5)]
        elif i % 4 == 2:
            fields = [rng.randint(MIN, MAX) for _ in range(5)]
        else:
            p = rng.choice(bounds)
            fields = [p, p if i % 8 == 3 else max(MIN, min(MAX,-p)), rng.choice(bounds),
                      rng.randint(-7, 7), rng.choice(bounds)]
        x, y, acc, last, after = fields
        kind = i % 3
        result.append((x, y, acc, last, kind, after if kind else 0))
    return result


def behavior_classes(vectors):
    signatures = list(zip(*vectors, strict=True))
    return {(a,b) for a,b in combinations(range(len(signatures)), 2) if signatures[a] != signatures[b]}


def split(outputs):
    counts = Counter(outputs)
    n = len(outputs)
    separated = n*(n-1)//2 - sum(v*(v-1)//2 for v in counts.values())
    entropy = -sum(v/n * log2(v/n) for v in counts.values())
    return separated, entropy


def regression():
    x = [[1,0,0,0]]
    zero = [[5,0,0,0]]
    checked_zero = [[1,0,0,0], [8,0,0,0], [5,0,0,0]]
    alive = [0,1]
    quiet, _ = native.choose([zero, checked_zero], alive, "boundary", 8)
    q, st = native.choose([zero, checked_zero], alive, "boundary", 12)
    assert quiet is None and q is not None and st["separated_pairs"] == 1
    assert outcome(zero, q, None) == 0 and outcome(checked_zero, q, None) is None
    acc = [[3,0,0,0],[1,0,0,0],[6,0,1,0]]
    last = [[4,0,0,0],[1,0,0,0],[6,0,1,0]]
    explicit = (2,1,0,0,1,3)
    assert outcome(acc,explicit,None)==5 and outcome(last,explicit,None)==3
    assert outcome(acc,(*explicit[:4],2,3),None)==3 and outcome(last,(*explicit[:4],2,3),None)==5
    event_gate=[[1,0,0,0],[4,0,0,0],[5,2,0,0],[10,1,2,0],[5,99,0,0],[11,3,4,0]]
    early,_=native.choose([x,event_gate],alive,"boundary",7)
    event,_=native.choose([x,event_gate],alive,"boundary",8)
    assert early is None and event[4]==2
    assert outcome(x,event,None)==-1 and outcome(event_gate,event,None)==99
    return dict(boundary_overflow=q, event_only_witness=event, sequence_values=[[5,3],[3,5]])


def run(archive):
    test = regression()
    stored = {r["id"]:r for r in load(archive/"v10-candidates.json.gz")}
    grid = independent_grid()
    totals, traces, timings = {}, [], {}
    for case in cases():
        if case["ambiguous"]:
            continue
        programs = [c["rows"] for c in stored[case["id"]]["initial"]]
        callee = case.get("prior_slot0")
        wide = [[outcome(rows, q, callee) for rows in programs] for q in grid]
        truth = [outcome(case["rows"],q,callee) for q in grid]
        wide_pairs = behavior_classes(wide)
        # Build columns for both compared programs and target in the same order.
        columns=list(zip(*wide,strict=True))
        wrong = {i for i,col in enumerate(columns) if any(a!=b for a,b in zip(col,truth,strict=True))}
        entry = dict(id=case["id"], candidates=programs, wide_distinct_pairs=sorted(wide_pairs),
                     wide_wrong=sorted(wrong), methods={})
        for method, name in enumerate(METHODS):
            trials = trace_search(programs,method,callee)
            all_truth=[outcome(case["rows"],q,callee) for q,_ in trials]
            first_pair={pair:index for pair in wide_pairs
                        if (index:=next((j+1 for j,(_,outs) in enumerate(trials)
                                        if outs[pair[0]]!=outs[pair[1]]),0))}
            first_wrong={i:index for i in wrong
                         if (index:=next((j+1 for j,(_,outs) in enumerate(trials)
                                         if outs[i]!=all_truth[j]),0))}
            entry["methods"][name] = dict(trials=trials, budgets={},
                pair_first_witness=[[*p,k] for p,k in sorted(first_pair.items())],
                wrong_first_witness=sorted(first_wrong.items()))
            for budget in BUDGETS:
                alive=list(range(len(programs)))
                chosen, stats=native.choose(programs,alive,method,budget,(),callee)
                clocks=[]
                for _ in range(3):
                    t=perf_counter_ns()
                    native.choose(programs,alive,method,budget,(),callee)
                    clocks.append(perf_counter_ns()-t)
                key=f"{name}_{budget}"
                timings.setdefault(key,[]).append(int(median(clocks)))
                keep=trials[:budget]
                seen=behavior_classes([v for _,v in keep])
                selected=dict(keep)[chosen] if chosen is not None else [0]*len(programs)
                pairs, entropy=split(selected)
                counts=Counter(selected)
                assert pairs==stats["separated_pairs"] and (not pairs or len(counts)==stats["distinct"])
                if method==2:
                    assert max(split(v)[0] for _,v in keep)==pairs
                else:
                    assert next((q for q,vec in keep if split(vec)[0]),None)==chosen
                separated_by_choice={(a,b) for a,b in combinations(alive,2) if selected[a]!=selected[b]}
                truth_by_test=[outcome(case["rows"],q,callee) for q,_ in keep]
                bad_seen={i for i in wrong if any(values[i]!=target for (_,values),target in zip(keep,truth_by_test,strict=True))}
                bad_selected={i for i in wrong if chosen is not None and selected[i]!=outcome(case["rows"],chosen,callee)}
                examples=[]
                for a,b in sorted(wide_pairs-seen)[:2]:
                    j=next(j for j in range(len(wide)) if wide[j][a]!=wide[j][b])
                    examples.append(dict(a=a,b=b,later_witness=grid[j],outputs=[wide[j][a],wide[j][b]]))
                detail=dict(asked=chosen,wrong_seen=len(bad_seen),wrong_selected=len(bad_selected),
                            pairs_ever_found=len(seen),wide_witnessed_pairs_ever_found=len(wide_pairs & seen),
                            wide_witnessed_pairs_selected=len(wide_pairs & separated_by_choice),
                            selected_entropy_bits=entropy,visible_miss_examples=examples,stats=stats)
                entry["methods"][name]["budgets"][budget]=detail
                tab=totals.setdefault(key,Counter())
                tab.update(dict(requests=1,candidate_pairs=stats["live_pairs"],selected_pairs=pairs,
                                candidate_executions=stats["executions"],numerical_probes=stats["probes"],
                                expected_information_sum_bits=entropy,wide_distinct_pairs=len(wide_pairs),
                                wide_pairs_found=len(seen&wide_pairs),wide_pairs_missed=len(wide_pairs-seen),
                                ever_found_pairs=len(seen),wrong_on_wider_inputs=len(wrong),
                                wrong_distinguished=len(bad_seen),wrong_eliminated_by_chosen=len(bad_selected),
                                sum_tests_to_first_wide_pair=sum(j for j in first_pair.values() if j<=budget),
                                sum_tests_to_first_wrong=sum(j for j in first_wrong.values() if j<=budget),
                                sequence_chosen=int(bool(chosen and chosen[4])),
                                overflow_on_selected=int(any(out is None for out in selected))))
        traces.append(entry)
    for counts in totals.values():
        counts["mean_information_bits"]=counts["expected_information_sum_bits"]/counts["requests"]
        counts["mean_tests_to_distinguished_pair"]=counts["sum_tests_to_first_wide_pair"]/counts["wide_pairs_found"]
        counts["mean_tests_to_distinguished_error"]=counts["sum_tests_to_first_wrong"]/counts["wrong_distinguished"]
    wall={k:dict(host_runs=len(v),median_per_request_ns=median(v),per_request_median_ns=v) for k,v in timings.items()}
    return dict(regression=test,methods=totals,independent_probes=len(grid)), dict(wide_grid=grid,traces=traces),wall


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    summary, trace, clocks=run(args.out)
    for name,obj in [("search-ablation.json",summary),("search-trials.json.gz",trace)]:
        path=args.out/name
        if args.check:
            assert load(path)==json.loads(json.dumps(obj)),name
        else:
            write(path,obj)
    if not args.check:
        write(args.out/"search-timing.json",clocks)
    for name in METHODS:
        print(name,summary["methods"][name+"_32"],clocks[name+"_32"]["median_per_request_ns"])


if __name__=="__main__":
    main()
