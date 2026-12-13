"""Historical diagnostics. Targets are used only to construct and validate test pairs."""
from collections import Counter, defaultdict
from itertools import combinations, permutations

import numpy as np

from experiments.native_modality_v10.learn.corpus import ADD, SUB, MUL, LT, SELECT, CALL, IMM
from experiments.native_modality_v10.learn.oracle import typed, sampled, value
from .runtime import GUIDES, SEEDS, inputs


def alternatives(graph):
    """Single perturbations. Yield all legal rewires rather than sampling negatives."""
    for i, row in enumerate(graph):
        op = row[0]
        if op < ADD:
            continue
        if i == len(graph) - 1 and op in (ADD, SUB, MUL):
            for other in (ADD, SUB, MUL):
                if other != op:
                    yield ["output_operator"], graph[:i] + [[other, *row[1:]]]
        if op in (SUB, LT, SELECT):
            copy = [list(r) for r in graph]
            left = 2 if op == SELECT else 1
            copy[i][left], copy[i][left + 1] = row[left + 1], row[left]
            yield ["swap"], copy
        for port in range(1, 4 if op == SELECT else 3):
            old = row[port]
            for new in range(i):
                if old == new:
                    continue
                copy = [list(r) for r in graph]
                copy[i][port] = new
                if not typed(copy):
                    continue
                categories = ["edge", f"port_{port}"]
                if (graph[old][0] <= IMM) != (graph[new][0] <= IMM):
                    categories.append("dependency")
                yield categories, copy


def pairs(data):
    seen = set()
    for example in data:
        if not example.dev:
            continue
        case = example.case
        graph, text = case["rows"], case["prompt"]
        key = text, tuple(map(tuple, graph))
        if key in seen or any(row[0] == CALL for row in graph):
            continue
        seen.add(key)
        assert typed(graph)
        probes = list(sampled(case))
        outputs = [value(graph, *q) for q in probes]
        for categories, candidate in alternatives(graph):
            if any(value(candidate, *q) != y for q, y in zip(probes, outputs, strict=True)):
                yield categories, inputs(text, graph), inputs(text, candidate)


def selection(policy, trials):
    names = ("output_operator", "swap", "edge", "port_1", "port_2", "port_3", "dependency")
    counts = {name: Counter() for name in names}
    for categories, positive, negative in trials:
        chosen, foil = policy.score(*positive), policy.score(*negative)
        outcome = "wins" if chosen > foil else "losses" if chosen < foil else "ties"
        same = policy.features(positive) == policy.features(negative)
        for key in categories:
            counts[key][outcome] += 1
            counts[key]["same_features"] += same
    result = {}
    for key, c in counts.items():
        total = c["wins"] + c["ties"] + c["losses"]
        result[key] = dict(pairs=total, wins=c["wins"], ties=c["ties"], losses=c["losses"],
                           same_features=c["same_features"],
                           accuracy=(c["wins"] + 0.5*c["ties"]) / total if total else None)
    return result


def controlled_swaps(policy):
    same_features = same_score = 0
    for a, b in combinations(range(1, 5), 2):
        def subtract(x, y):
            graph = [[x, 0, 0, 0], [y, 0, 0, 0], [SUB, 0, 1, 0]]
            return inputs("adjust the retained reading", graph), value(graph, 4, 1, -2, 7)
        left, x = subtract(a, b)
        right, y = subtract(b, a)
        assert x != y
        same_features += policy.features(left) == policy.features(right)
        same_score += policy.score(*left) == policy.score(*right)
    return dict(pairs=6, same_features=same_features, same_score=same_score)


def collisions(data, features):
    contexts = defaultdict(list)
    for i, example in enumerate(data):
        if example.dev:
            key = example.case["prompt"], tuple(map(tuple, example.feedback))
            contexts[key].append((features[i].tobytes(), example.utility))
    pairs = identical = 0
    for rows in contexts.values():
        for (lhs, a), (rhs, b) in combinations(rows, 2):
            if a != b:
                pairs += 1
                identical += lhs == rhs
    return dict(contexts=len(contexts), distinct_utility_pairs=pairs, same_features=identical)


def relabel(policy, data):
    changes = unequal_features = unequal_scores = graphs = 0
    for example in data:
        if not any(r[0] == CALL for r in example.graph):
            continue
        graphs += 1
        args = example.arguments()
        baseline, expected = policy.features(args), policy.score(*args)
        for perm in permutations(range(4)):
            renamed = [[op, perm[a] if op == CALL else a, b, c] for op, a, b, c in example.graph]
            if tuple(map(tuple, example.graph)) == tuple(map(tuple, renamed)):
                continue
            args = inputs(example.case["prompt"], renamed, example.origin, example.feedback)
            changes += 1
            unequal_features += policy.features(args) != baseline
            unequal_scores += policy.score(*args) != expected
    return dict(call_examples=graphs, changed_renamings=changes, unequal_features=unequal_features,
                unequal_scores=unequal_scores)


def verify_schedule(features, weights, index, scores):
    """Accumulate each product in guest order with separate binary32 rounding."""
    expected = np.full(len(features), weights["guide_b2"][index], dtype="f")
    for h in range(24):
        activation = np.full(len(features), weights["guide_b1"][index, h], dtype="f")
        for j in range(122):
            activation += features[:, j] * weights["guide_w1"][index, h, j]
        expected += np.maximum(activation, 0) * weights["guide_w2"][index, h]
    assert np.isfinite(scores).all() and np.array_equal(expected, scores)


def audit(data, features, weights, policy):
    trials = list(pairs(data))
    args = [e.arguments() for e in data]
    result = {"historical_examples": len(data), "behaviorally_distinct_pairs": len(trials)}
    for mode, name in enumerate(GUIDES):
        stats = result[name] = dict(collisions=collisions(data, features[mode]), seeds={})
        for i, seed in enumerate(SEEDS):
            policy.select(mode, i)
            scores = np.array([policy.score(*a) for a in args], dtype="f")
            verify_schedule(features[mode], weights, 3 * mode + i, scores)
            swaps = controlled_swaps(policy)
            assert swaps["same_features"] == (0 if mode else 6)
            renaming = relabel(policy, data)
            if mode:
                assert not renaming["unequal_features"] and not renaming["unequal_scores"]
            stats["seeds"][str(seed)] = dict(matched_cpu_scores=len(scores),
                selection=selection(policy, trials), controlled_swaps=swaps, relabel=renaming)
        print(name, stats["collisions"], flush=True)
    return result
