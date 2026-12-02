"""Compare execution-selected reference corrections to uniform corrections from the same training prompts."""
import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
import random
import tempfile

from run import V2, read_rows, score, sha, verifier_hashes

MISMATCH = "state, pixels or frame status differs"


def tape_seed(seed, purpose, ident):
    return int(sha(f"v2-correction/{seed}/{purpose}/{ident}".encode())[:8],16)


def evidence(result):
    return {k:result.get(k) for k in ("category","encoded","functional_pass","frames","error","code_sha256")}


def validate_events(rows, attempts):
    train = {r["id"]:r for r in rows if r["split"]=="train"}
    grouped = defaultdict(dict)
    if not attempts:
        raise ValueError("the train feedback cohort is empty")
    for event in attempts:
        row = train.get(event["id"])
        if (row is None or any(event.get(k)!=row[k] for k in ("prompt","family","split")) or
                event.get("arm")!="native" or type(event.get("functional_pass")) is not bool):
            raise ValueError(f"attempt outside the original scored native training cohort: {event['id']}")
        i = event.get("trial")
        if type(i) is not int or i<0 or i in grouped[row["id"]]:
            raise ValueError(f"invalid or repeated trial for {row['id']}")
        grouped[row["id"]][i]=event
    expected = set(range(len(next(iter(grouped.values())))))
    if any(set(events)!=expected for events in grouped.values()):
        raise ValueError("all attempted tasks must share one complete greedy and sampled panel")
    if len({train[i]["prompt"] for i in grouped})!=len(grouped):
        raise ValueError("the attempted panel contains duplicated natural-language prompts")
    return train,grouped


def build(rows, attempts, *, seed, limit, copies):
    if limit<1 or copies<1:
        raise ValueError("limit and repetitions must be positive")
    train,grouped = validate_events(rows,attempts)
    ranking,audit = [],[]
    for task in sorted(grouped):
        events = grouped[task]
        confirmed = []
        audit_seed = tape_seed(seed,"candidate",task)
        for trial,event in sorted(events.items()):
            output = {k:event[k] for k in ("ids","stop_reason","raw","source") if k in event}
            public = score(train[task],output,"native",hidden=False)
            independent = score(train[task],output,"native",hidden=True,seed=audit_seed)
            # A wrong final state/frame on both tapes qualifies. Syntax failures,
            # timeouts, execution faults and truncated outputs do not qualify.
            wrong = (not event["functional_pass"] and event["stop_reason"]=="commit"
                     and public["encoded"] and independent["encoded"]
                     and public.get("error")==MISMATCH and independent.get("error")==MISMATCH)
            if wrong:
                confirmed.append(trial)
            digest = sha(json.dumps(event,sort_keys=True,separators=(",",":")).encode())
            audit.append(dict(id=task,trial=trial,attempt_sha256=digest,original_passed=event["functional_pass"],
                              public=evidence(public),independent=evidence(independent),independent_seed=audit_seed,
                              confirmed_behavior_failure=wrong))
        if confirmed:
            ranking.append(dict(id=task,greedy_failed=0 in confirmed,confirmed_trials=confirmed,
                                failures=len(confirmed),attempts=len(events)))
    ranking.sort(key=lambda r:(not r["greedy_failed"],-Fraction(r["failures"],r["attempts"]),r["id"]))
    hard_ids = [r["id"] for r in ranking[:limit]]
    random_ids = random.Random(seed).sample(sorted(grouped),len(hard_ids))
    verified = {}
    for task in sorted(set(hard_ids) | set(random_ids)):
        row = train[task]
        gold_seed = tape_seed(seed,"gold",task)
        run = score(row,dict(ids=row["native"],stop_reason="commit"),"native",hidden=True,seed=gold_seed)
        if not run["functional_pass"] or run["code_sha256"]!=row["code_sha256"]:
            raise ValueError(f"reference correction failed independent verification: {task}")
        verified[task]=dict(seed=gold_seed,result=evidence(run))
    pools = {}
    # Canonical ordering avoids a ranking/order confound in the reused optimizer sampler.
    for name,ids in (("hard",hard_ids),("random",random_ids)):
        pool=[]
        for _ in range(copies):
            for task in sorted(ids):
                r=train[task]
                pool.append({k:r[k] for k in ("id","prompt","family","split","assembly","native","code_sha256")} |
                            dict(replay_kind="reference_correction"))
        pools[name]=pool
    report=dict(method="Rank by confirmed greedy behavioral failure, then confirmed behavioral failures divided by all attempts, then task ID. A failure must be logged, linked to a completed image, and give wrong state, pixels or status on both independent and original public tapes.",
                random_method="Uniform sample without replacement from sorted attempted train IDs, using the recorded Python random.Random seed. Natural overlap is retained.",
                seed=seed,limit=limit,copies_per_task=copies,attempts=len(attempts),attempted_tasks=len(grouped),
                attempted_ids=sorted(grouped),eligible_tasks=len(ranking),ranking=ranking,hard_ids=hard_ids,
                random_ids=random_ids,overlap=sorted(set(hard_ids)&set(random_ids)),reference_checks=verified,
                replay_rows={name:len(pool) for name,pool in pools.items()})
    return pools,report,audit


def write_rows(path,rows):
    with path.open("x") as handle:
        for row in rows:
            handle.write(json.dumps(row,separators=(",",":"))+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus",type=Path,default=V2/"data/verified.jsonl")
    p.add_argument("--attempts",type=Path,required=True)
    p.add_argument("--out-dir",type=Path,required=True)
    p.add_argument("--seed",type=int,default=20261204)
    p.add_argument("--limit",type=int,default=12)
    p.add_argument("--copies",type=int,default=8)
    a=p.parse_args()
    if a.out_dir.exists():
        p.error("choose a fresh output directory")
    with a.attempts.open() as handle:
        attempts=[json.loads(line) for line in handle if line.strip()]
    pools,report,audit=build(read_rows(a.corpus),attempts,seed=a.seed,limit=a.limit,copies=a.copies)
    a.out_dir.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out_dir.parent) as tmp:
        stage=Path(tmp)/"artifacts"
        stage.mkdir()
        write_rows(stage/"audit.jsonl",audit)
        for name,rows in pools.items():
            write_rows(stage/(name+".jsonl"),rows)
        report.update(attempts_sha256=sha(a.attempts.read_bytes()),corpus_sha256=sha(a.corpus.read_bytes()),
                      verifier_sha256=verifier_hashes(),artifact_sha256={p.name:sha(p.read_bytes()) for p in sorted(stage.iterdir())})
        (stage/"selection.json").write_text(json.dumps(report,indent=2)+"\n")
        stage.rename(a.out_dir)
    print(json.dumps({k:report[k] for k in ("attempts","attempted_tasks","eligible_tasks","replay_rows","overlap")}))


if __name__=="__main__":
    main()
