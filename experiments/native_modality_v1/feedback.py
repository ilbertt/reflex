"""Build a native replay pool using only verified trajectories on original train prompts."""
import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile

from corpus import ROOT, verify
from native_path import link


@dataclass(frozen=True)
class Limits:
    positives: int = 96
    corrections: int = 48
    per_prompt: int = 2
    min_failures: int = 2
    deduplicate: bool = True
    alternatives_only: bool = False


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_train_corpus(path):
    train = {}
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            if row["split"] == "train":
                if row["id"] in train:
                    raise ValueError(f"duplicate corpus ID {row['id']}")
                train[row["id"]] = row
    return train


def read_attempts(paths, train):
    """Reject mixed evaluation files before linking any candidate or writing output."""
    events, seen = [], set()
    for path in paths:
        with path.open() as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                sample = json.loads(line)
                ident = sample.get("id")
                if sample.get("split") != "train" or ident not in train:
                    raise ValueError(f"{path}:{n}: attempt outside train cohort")
                ref = train[ident]
                if (sample.get("prompt"), sample.get("family")) != (ref["prompt"], ref["family"]):
                    raise ValueError(f"{path}:{n}: prompt or family mismatch")
                if sample.get("arm") != "native" or type(sample.get("functional_pass")) is not bool:
                    raise ValueError(f"{path}:{n}: expected a scored native model attempt")
                if sample.get("stop_reason") not in {"length", "eos", "commit"}:
                    raise ValueError(f"{path}:{n}: missing or unknown generation stop condition")
                key = sha(json.dumps(sample, sort_keys=True, separators=(",", ":")).encode())
                if key in seen:
                    continue
                seen.add(key)
                events.append((sample, dict(file=path.name, line=n, record_sha256=key)))
    return events


def probe(row, words, seed):
    if not isinstance(words, list) or not words or any(type(w) is not int for w in words):
        return False, None, dict(error="not a nonempty sequence of integer IDs", frames=0)
    if len(words) > 65536:
        return False, None, dict(error="symbol count exceeds ABI limit", frames=0)
    try:
        code = link(words)
    except ValueError as exc:
        return False, None, dict(error=str(exc), frames=0)
    public = verify(row, code, hidden=False)
    if not public["functional_pass"]:
        return False, code, public
    # This task is a known training ID. A separate seed supplies additional
    # initial arena values, clocks and input sequences. No held-out task or
    # default evaluation seed is consulted when constructing feedback.
    further = verify(row, code, hidden=True, seed=seed)
    observation = dict(public=public, fresh=further, seed=seed,
                       frames=public["frames"] + further["frames"])
    return further["functional_pass"], code, observation


def replay_row(ref, words, code, kind, evidence, observation):
    return dict(id=ref["id"], family=ref["family"], template=ref["template"], split="train",
                prompt=ref["prompt"], native=words, assembly=ref["assembly"] if words == ref["native"] else "",
                replay_arm="native", replay_kind=kind, code_sha256=sha(code), code_hex=code.hex(),
                evidence=evidence, verification=observation)


def balanced(items, limit):
    """Iterate families round-robin while preserving the ordered preferences within each."""
    pools = defaultdict(deque)
    for row in items:
        pools[row["family"]].append(row)
    result = []
    while len(result) < limit and any(pools.values()):
        for family in sorted(pools):
            if pools[family]:
                result.append(pools[family].popleft())
            if len(result) == limit:
                break
    return result


def build(train, events, limits=Limits(), seed=20261201):
    if min(limits.positives, limits.corrections) < 0 or min(limits.per_prompt, limits.min_failures) < 1:
        raise ValueError("invalid replay limits")
    failures, successes = defaultdict(list), defaultdict(list)
    counts = Counter()
    seen_targets = set()
    solved = set()
    for sample, evidence in events:
        row = train[sample["id"]]
        if (row["split"],sample["split"],sample["prompt"],sample["family"]) != (
                "train","train",row["prompt"],row["family"]):
            raise ValueError("feedback outside original training cohort")
        if sample["stop_reason"] != "commit":
            failures[row["id"]].append(evidence)
            counts["incomplete_generation"] += 1
            continue
        words = sample["ids"]
        replay_seed = int(sha(f"{seed}/{row['id']}".encode())[:8], 16)
        passed, code, observation = probe(row, words, replay_seed)
        if not passed:
            failures[row["id"]].append(evidence)
            counts["rejected_on_execution_or_link"] += 1
            if sample["functional_pass"]:
                counts["claimed_success_rejected"] += 1
            continue
        if not sample["functional_pass"]:
            counts["original_failure_not_admitted"] += 1
            continue
        is_ref = words == row["native"]
        kind = "sampled_reference" if is_ref else "sampled_alternative"
        counts["verified_" + kind] += 1
        solved.add(row["id"])
        if limits.alternatives_only and is_ref:
            continue
        key = (row["id"], tuple(words))
        if limits.deduplicate and key in seen_targets:
            counts["duplicate_positive_target"] += 1
            continue
        seen_targets.add(key)
        successes[row["id"]].append(replay_row(row, words, code, kind, evidence, observation))

    positive_pool = []
    for ident in sorted(successes):
        # Preserve alternatives when the model also reproduced the reference.
        options = sorted(successes[ident], key=lambda r: (r["replay_kind"] != "sampled_alternative",
                                                          r["evidence"]["record_sha256"]))
        positive_pool.extend(options[:limits.per_prompt])
    positives = balanced(positive_pool, limits.positives)

    correction_pool = []
    for ident in sorted(failures, key=lambda i: (-len(failures[i]), i)):
        if ident in solved or len(failures[ident]) < limits.min_failures:
            continue
        row = train[ident]
        replay_seed = int(sha(f"{seed}/{ident}".encode())[:8], 16)
        ok, code, observation = probe(row, row["native"], replay_seed)
        if not ok or sha(code) != row["code_sha256"]:
            raise RuntimeError(f"corpus correction failed revalidation for {ident}")
        evidence = dict(failed_attempts=len(failures[ident]), records=failures[ident])
        correction_pool.append(replay_row(row, row["native"], code, "reference_correction",
                                          evidence, observation))
    corrections = balanced(correction_pool, limits.corrections)
    replay = positives + corrections
    summary = dict(unique_attempts=len(events), attempted_train_prompts=len({r["id"] for r,_ in events}),
                   reconfirmed_successes=sum(counts[k] for k in ("verified_sampled_reference","verified_sampled_alternative")),
                   eligible_positives=len(positive_pool), eligible_corrections=len(correction_pool),
                   admitted=dict(Counter(r["replay_kind"] for r in replay)), rows=len(replay),
                   prompt_count=len({r["id"] for r in replay}), diagnostics=dict(counts),
                   limits=vars(limits), seed=seed)
    return replay, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, default=ROOT/"dataset/verified.jsonl")
    p.add_argument("--attempts", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-positives", type=int, default=96)
    p.add_argument("--max-corrections", type=int, default=48)
    p.add_argument("--per-prompt", type=int, default=2)
    p.add_argument("--min-failures", type=int, default=2)
    p.add_argument("--keep-duplicate-targets", action="store_true")
    p.add_argument("--alternatives-only", action="store_true")
    p.add_argument("--seed", type=int, default=20261201)
    args = p.parse_args()
    summary_file = args.out.with_suffix(".summary.json")
    if args.out.exists() or summary_file.exists():
        p.error("output already exists, choose a new replay path")
    train = read_train_corpus(args.corpus)
    events = read_attempts(args.attempts, train)
    limits = Limits(args.max_positives, args.max_corrections, args.per_prompt,
                    args.min_failures, not args.keep_duplicate_targets, args.alternatives_only)
    replay, summary = build(train, events, limits, args.seed)
    summary["corpus_sha256"] = sha(args.corpus.read_bytes())
    summary["attempt_files"] = {p.name: sha(p.read_bytes()) for p in args.attempts}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        tmp = Path(temp)/"replay"
        tmp.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in replay))
        summary["replay_sha256"] = sha(tmp.read_bytes())
        tmp.replace(args.out)
    summary_file.write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({k:summary[k] for k in ("unique_attempts","rows","admitted","diagnostics")}))


if __name__=="__main__":
    main()
