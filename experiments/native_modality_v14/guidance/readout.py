"""Capture all six historical guest traces, or rescore archived traces offline."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import tempfile

from experiments.native_modality_v10.learn.oracle import typed
from experiments.native_modality_v11.study.experiment import read, write
from experiments.native_modality_v11.study.guest import transaction, select
from experiments.native_modality_v12.study.panel import cases
from experiments.native_modality_v12.study.verifier import Judge, wanted
from .runtime import GUIDES, SEEDS, HERE, Policy, inputs


def capture(image, out, case):
    from ..machine.transport import Terminal
    out.mkdir(parents=True, exist_ok=True)
    with Terminal(image) as term:
        for mode, name in enumerate(GUIDES):
            for index, seed in enumerate(SEEDS):
                start = len(term.transcript)
                for command in ("/reset", "/synth 2", "/compact 1", "/ask 3", "/limits 10000 0",
                                f"/guide {mode}", f"/seed {index}", "/trace 1"):
                    rows = term.request(command)
                    assert select(rows, "DONE")[0][0] == 0, (command, rows)
                tx = transaction(term, case["prompt"], lambda q: wanted(case, q))
                write(out / f"{name}-{seed}.json.gz",
                      dict(serial=term.transcript[start:], transaction=tx, case=case["id"]))
                print(name, seed, "captured", flush=True)


def queues(serial, case):
    """Reconstruct only the labels already supplied at each decision."""
    feedback, batch, query = [], [], None
    for event in serial:
        line = event["line"]
        tokens = line.split()
        if event["direction"] == "human":
            if line.startswith("/answer "):
                assert query is not None
                label = [6, 0] if tokens[1] == "overflow" else [0, int(tokens[1])]
                assert tuple(label) == wanted(case, query)
                feedback.append(query + label)
                query = None
            elif not line.startswith("/"):
                assert line == case["prompt"]
            continue
        if line.startswith("QUESTION "):
            query = list(map(int, tokens[2:]))
        if line.startswith("ACTION_OPTION "):
            row = list(map(int, tokens[1:]))
            assert len(row) == 16 and row[1] == len(batch) and row[4] == 1
            batch.append((row, []))
        if line.startswith("OPTION_ROW "):
            batch[-1][1].append(list(map(int, tokens[1:])))
        if line.startswith("SEARCH_ACTION "):
            receipt = list(map(int, tokens[1:]))
            assert len(batch) == receipt[1] and receipt[3] == 1
            for opt, graph in batch:
                assert opt[2:4] == receipt[1:3] and opt[-1] == len(graph) and typed(graph)
            chosen = batch[receipt[2]][0]
            assert chosen[6:14] == [receipt[0], *receipt[4:11]] and chosen[14] == receipt[14]
            assert receipt[12] == len(feedback)
            yield batch, list(feedback), receipt
            batch = []
    assert not batch


def analyze(policy, record, case, mode, index):
    assert record["case"] == case["id"]
    policy.select(mode, index)
    serial = record["serial"]
    guest = [ev["line"] for ev in serial if ev["direction"] == "guest"]
    for field, value in (("GUIDE", mode), ("SEED", index), ("COMPACT", 1), ("SYNTH", 2)):
        assert select(guest, field) == [[value]]
    judge = Judge(case)
    count = options = exact_available = 0
    changes = Counter()
    quality = Counter()
    exact = Counter()
    chosen_ranks, previous_edits = set(), 0
    parents = Counter()
    for batch, feedback, receipt in queues(serial, case):
        count += 1
        options += len(batch)
        verdicts = [judge.score(graph) for _, graph in batch]
        exact_available += any(v["exact"] for v in verdicts)
        base = receipt[2]
        family = batch[base][0]
        parents[str(family[8])] += 1
        if family[8] == 9:
            # Search source 9 is a previously executed elite edit.
            assert family[9] in chosen_ranks
            previous_edits += 1
        chosen_ranks.add(receipt[0])
        choices = {"fixed": 0}
        for name, control in (("normal", 0), ("prompt_permuted", 2), ("feedback_permuted", 3)):
            scores = []
            for option, graph in batch:
                args = inputs(case["prompt"], graph, option[7:14], feedback, control)
                score = policy.score(*args)
                if control == 0:
                    assert int(score * 1024) == option[14], (mode, index, option, score)
                scores.append(score)
            choices[name] = max(range(len(batch)), key=scores.__getitem__)
        assert choices["normal"] == base
        for name, idx in choices.items():
            verdict = verdicts[idx]
            changes[name] += idx != base
            quality[name] += 1 - sum(verdict["errors"].values()) / verdict["test_count"]
            exact[name] += verdict["exact"]
    assert select(guest, "ACTION_COUNTS") == [[options, count, count, 0]]
    return dict(queues=count, options=options, exact_options_available_in_queues=exact_available,
                matched_transported_scores=options, matched_winners=count, parent_sources=dict(parents),
                selected_edits_reusing_previous_choice=previous_edits,
                changes_from_normal=dict(changes), exact_selections=dict(exact),
                mean_pass_fraction={k: v / count for k, v in quality.items()})


def audit(traces, weights, work, case):
    policy = Policy(work, weights=weights)
    results = dict(case=case["id"], weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    for mode, name in enumerate(GUIDES):
        results[name] = {}
        for index, seed in enumerate(SEEDS):
            record = read(traces / f"{name}-{seed}.json.gz")
            row = analyze(policy, record, case, mode, index)
            results[name][str(seed)] = row
            print(name, seed, "matched", row["options"], "options in", row["queues"], "queues")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--image", type=Path, help="Omit to replay stored transcripts")
    parser.add_argument("--weights", type=Path, default=HERE / "weights.h")
    parser.add_argument("--out", type=Path, help="CPU summary. Omit for capture only.")
    args = parser.parse_args()
    historical = next(c for c in cases() if c["id"] == "04.primary")
    if args.image:
        capture(args.image, args.traces, historical)
    if args.out:
        with tempfile.TemporaryDirectory() as work:
            write(args.out, audit(args.traces, args.weights, Path(work), historical))
    elif not args.image:
        parser.error("supply --image or --out")
