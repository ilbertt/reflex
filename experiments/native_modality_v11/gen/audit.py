"""Replay v10 candidate origins, numerical witnesses, and controlled greedy failures."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.native_modality_v10.bench.panel import cases
from experiments.native_modality_v10.learn import diagnostics
from experiments.native_modality_v10.learn.oracle import evaluate, sampled, typed, value
from experiments.native_modality_v10.learn.study import load, write
from .host import Generator, read_features


def graft(host, position, donor, replacement):
    """Independently copy SSA dependency trees after a donor-node substitution."""
    emitted = []

    def visit(graph, node):
        if graph is host and node == position:
            # Distinct Python objects preserve donor identity for self-recombination.
            return visit(donor, replacement)
        row = graph[node].copy()
        refs = {11: (1, 2, 3), 12: (2, 3)}.get(row[0], (1, 2) if row[0] >= 6 else ())
        for index in refs:
            row[index] = visit(graph, row[index])
        emitted.append(row)
        return len(emitted) - 1

    visit(host, len(host) - 1)
    return emitted


def audit_wave(gen, case, stored, wave, cap, replies):
    prior = case.get("prior_slot0")
    result = gen.generate(case["prompt"], bool(prior), wave, cap, replies, prior)
    assert result == [{k: c[k] for k in ("rows", "source", "rank")} for c in stored], case["id"]
    parents = gen.parents()
    probes = sampled(case)
    distinct = set()
    traces = []
    for c in result:
        source, rank, program = c["source"], c["rank"], c["rows"]
        key = tuple(map(tuple, program))
        assert key not in distinct and typed(program, prior)
        distinct.add(key)
        origin = []
        if source <= 3:
            assert program == parents[source, rank]
        else:
            origin = gen.edit_origin(rank)
            left, right = origin
            a = parents[tuple(left[:2])]
            # A shallow outer copy distinguishes the donor even when both parents coincide.
            b = list(parents[tuple(right[:2])])
            if source == 4:
                rebuilt = a.copy()
                rebuilt[left[2]] = b[right[2]]
            elif source == 5:
                rebuilt = graft(a, left[2], b, right[2])
            else:
                raise ValueError(source)
            assert program == rebuilt, (case["id"], source, rank, origin)
        outputs = [value(program, *probe, prior) for probe in probes]
        for x, y, acc, last, status, expected in replies:
            actual = value(program, x, y, acc, last, prior)
            assert (actual is None if status else actual == expected)
        traces.append(dict(source=source, rank=rank, origin=origin, rows=program, outputs=outputs))
    return dict(parents=[dict(source=s, rank=r, rows=p) for (s,r),p in parents.items()],
                probes=probes, candidates=traces, cost=gen.last_stats)


def audit(v10, saved):
    # These controls deliberately see labelled truth. Only this diagnostic and the
    # independent evaluator import them. The generator receives raw prompt features.
    causes = diagnostics.run(v10 / "learn")
    assert causes == load(v10 / "learn/diagnostics.json")
    records = {r["id"]: r for r in load(saved / "v10-candidates.json.gz")}
    model = read_features(v10 / "learn/held-features.npz")
    groups = {}
    ranked = Counter()
    origins = []
    with TemporaryDirectory() as tmp:
        gen = Generator(v10, model, tmp)
        for case in cases():
            previous = records[case["id"]]
            if case["ambiguous"]:
                continue
            prior = case.get("prior_slot0")
            for k in (1,5):
                actual = gen.generate(case["prompt"], bool(prior), 0, k, callee=prior)
                assert [c["rows"] for c in actual] == [c["rows"] for c in previous["initial"][:k]]
            descriptors = [("initial", 0, 16, []), ("revision", 1, 32, [])]
            if "feedback_revision" in previous:
                descriptors.append(("feedback_revision", 1, 32, [previous["oracle_disjoint_single_probe"]]))
            entry = dict(id=case["id"], prompt=case["prompt"], waves={})
            for name, wave, cap, replies in descriptors:
                trace = audit_wave(gen, case, previous[name], wave, cap, replies)
                entry["waves"][name] = trace
                for c in trace["candidates"]:
                    ranked[f"source_{c['source']}"] += 1
            origins.append(entry)
            success = any(c["exact"] for key in ("initial", "revision") for c in previous[key])
            groups.setdefault(case["group"], {})[case["author"]] = bool(success)
    links = v10 / "learn/link"
    linked_cases=load(links / "corpus.json.gz")["held"]
    linked_guest={c["id"]:c for boot in load(links/"guest.json.gz") for c in boot["cases"]}
    linked_counts={kind:Counter() for kind in ("supported","independent")}
    linked_traces=[]
    with TemporaryDirectory() as tmp:
        gen=Generator(v10, read_features(links/"features.npz"),tmp)
        for case in linked_cases:
            previous=linked_guest[case["id"]]
            counts=linked_counts[case["kind"]]
            counts["requests"]+=1
            counts["greedy_correct"]+=previous["exact"]
            counts["greedy_decline_or_rejected"]+=(previous["install_status"]!=0)
            counts["greedy_accepted_wrong"]+=(previous["install_status"]==0 and not previous["exact"])
            counts["emitted_call_when_accepted"]+=(previous["install_status"]==0 and previous["emitted_call"])
            counts["callee_fixed_oracle_caller_correct"]+=evaluate(case["rows"],case)["exact"]
            initial=gen.generate(case["prompt"],True,0,16)
            second=gen.generate(case["prompt"],True,1,32)
            trace=[]
            for c in initial+second:
                trace.append(dict(**c,exact=evaluate(c["rows"],case)["exact"]))
            for budget in (1,5,16,32,48):
                counts[f"pool_coverage_{budget}"]+=any(c["exact"] for c in trace[:budget])
            counts["coverage_with_native_call"]+=any(c["exact"] and any(r[0]==12 for r in c["rows"]) for c in trace)
            linked_traces.append(dict(id=case["id"],candidates=trace))
    return dict(
        checked_proposals=dict(ranked), audited_waves=sum(len(r["waves"]) for r in origins),
        audited_requests=len(origins), audited_coverage_by_structure_and_wording=groups,
        greedy_controlled_interventions={k: v["summary"] for k, v in causes["arms"].items()},
        literal_bank=dict(requests=causes["literal_requests"],available=causes["covered_literal_requests"]),
        output_encoding="int32 or null for eager checked overflow",
        routing=load(v10/"router/calibration.json")["report"],
        fixed_correct_callee_link_controls=linked_counts,
    ), origins, linked_traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v10", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    summary, traces, links = audit(args.v10, args.out)
    for name, data in [("candidate-audit.json", summary), ("candidate-origin-and-outputs.json.gz", traces),
                       ("linked-candidate-coverage.json.gz",links)]:
        path = args.out / name
        if args.check:
            assert load(path) == json.loads(json.dumps(data)), name
        else:
            write(path, data)
    print(summary)


if __name__ == "__main__":
    main()
