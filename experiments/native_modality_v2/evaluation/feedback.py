"""Re-execute sampled native outputs on training-only public and independent hidden tapes."""
import argparse
from collections import Counter
import json
from pathlib import Path

from run import V2, read_rows, score, sha


def build(rows, attempts, seed, max_per_prompt, include_corrections):
    train = {r["id"]:r for r in rows if r["split"]=="train"}
    reserved_images = {r["code_sha256"] for r in rows if r["split"]!="train"}
    reserved_images.update(sha(bytes.fromhex(r["upstream_code_hex"])) for r in rows if r["split"]!="train")
    # Validate the entire input before processing any model output.
    for event in attempts:
        row = train.get(event["id"])
        if (row is None or event["split"]!="train" or event["arm"]!="native" or
                any(event[k]!=row[k] for k in ("prompt","family"))):
            raise ValueError(f"attempt outside the original native training cohort: {event['id']}")
    replay, audit = [], []
    seen = set()
    successes = Counter()
    for i, event in enumerate(attempts):
        row = train[event["id"]]
        audit_seed = int(sha(f"{seed}/{row['id']}".encode())[:8],16)
        observation = dict(id=row["id"],index=i,trial=event["trial"],audit_seed=audit_seed)
        audit.append(observation)
        if not event["functional_pass"]:
            observation["status"] = "failed_original_execution"
            continue
        public = score(row,event,"native",hidden=False)
        observation["public"] = public
        if not public["functional_pass"]:
            observation["status"] = "failed_public_replay"
            continue
        additional = score(row,event,"native",hidden=True,seed=audit_seed)
        observation["audit"] = additional
        if not additional["functional_pass"]:
            observation["status"] = "failed_independent_tapes"
            continue
        if additional["code_sha256"] in reserved_images:
            observation["status"] = "excluded_reserved_image_digest"
            continue
        key = (row["id"],additional["code_sha256"])
        if key in seen or successes[row["id"]] >= max_per_prompt:
            observation["status"] = "verified_but_duplicate_or_capped"
            continue
        seen.add(key)
        successes[row["id"]] += 1
        replay_kind = "sampled_reference" if row["native"]==event["ids"] else "sampled_alternative"
        # A generated alternative has no verified textual assembly label.
        replay.append({k:row[k] for k in ("id","prompt","family","split")} |
                      dict(native=event["ids"],assembly=row["assembly"] if replay_kind=="sampled_reference" else "",
                           replay_kind=replay_kind,attempt_index=i,code_sha256=additional["code_sha256"]))
        observation["status"] = replay_kind
    if include_corrections:
        # Train reference targets for actually attempted, never-solved tasks, explicitly
        # distinguished from successful model proposals and verified on independent tapes.
        for task_id in sorted({e["id"] for e in attempts}-successes.keys()):
            row = train[task_id]
            audit_seed = int(sha(f"{seed}/{task_id}".encode())[:8],16)
            output = dict(ids=row["native"],stop_reason="commit")
            observed = score(row,output,"native",hidden=True,seed=audit_seed)
            if not observed["functional_pass"]:
                raise ValueError(f"invalid reference correction for {task_id}")
            replay.append({k:row[k] for k in ("id","prompt","family","split","native","assembly")} |
                          dict(replay_kind="reference_correction",code_sha256=observed["code_sha256"]))
            audit.append(dict(id=task_id,status="reference_correction",audit_seed=audit_seed,audit=observed))
    return replay,audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus",type=Path,default=V2/"data/verified.jsonl")
    p.add_argument("--attempts",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=20261203)
    p.add_argument("--max-per-prompt",type=int,default=2)
    p.add_argument("--include-corrections",action="store_true")
    args = p.parse_args()
    audit_path = args.out.with_suffix(".audit.jsonl")
    summary_path = args.out.with_suffix(".summary.json")
    if args.max_per_prompt<1 or any(p.exists() for p in (args.out,audit_path,summary_path)):
        p.error("choose fresh output and positive cap per prompt")
    attempts = [json.loads(line) for line in args.attempts.read_text().splitlines() if line.strip()]
    replay,audit = build(read_rows(args.corpus),attempts,args.seed,args.max_per_prompt,args.include_corrections)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    for dest,data in ((args.out,replay),(audit_path,audit)):
        with dest.open("x") as handle:
            for entry in data:
                handle.write(json.dumps(entry,separators=(",",":"))+"\n")
    report = dict(attempts=len(attempts),attempted_tasks=len({r["id"] for r in attempts}),
                  training_rows=len(replay),admitted=dict(Counter(r["replay_kind"] for r in replay)),
                  decisions=dict(Counter(r["status"] for r in audit)),seed=args.seed,
                  attempts_sha256=sha(args.attempts.read_bytes()),corpus_sha256=sha(args.corpus.read_bytes()))
    summary_path.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__=="__main__":
    main()
