"""Regrade archived generations with frozen execution tapes; preserve original neural and construction measurements."""
import argparse
import json
from pathlib import Path
import tempfile

from run import V2, read_rows, score, sha, summary, verifier_hashes


def regrade(source, dest, corpus_path):
    source_summary = source.with_suffix(".summary.json")
    dest_summary = dest.with_suffix(".summary.json")
    if any(p.exists() for p in (dest,dest_summary)) or dest.resolve()==source.resolve():
        raise ValueError("regrading needs a fresh output pair; original records are preserved")
    corpus = {r["id"]:r for r in read_rows(corpus_path)}
    original = json.loads(source_summary.read_text())
    hashes = verifier_hashes()
    records = []
    changed = []
    with source.open() as handle:
        for n,line in enumerate(handle,1):
            event = json.loads(line)
            row = corpus[event["id"]]
            if any(event[k]!=row[k] for k in ("id","family","split","prompt")):
                raise ValueError(f"{source}:{n}: corpus metadata differs")
            output = {k:event[k] for k in ("ids","stop_reason","raw","source") if k in event}
            new = score(row,output,event["arm"],hidden=row["split"]!="train")
            for k in ("valid_abi","encoded","code_sha256","code_bytes"):
                if new.get(k)!=event.get(k):
                    raise ValueError(f"{source}:{n}: {k} changed before functional verification")
            record = event.copy()
            old_fields = ("category","functional_pass","frames","error","behavior_pass","verifier","execution_ns")
            record["prior_execution"]={k:event[k] for k in old_fields if k in event}
            for k in old_fields:
                if k in new:
                    record[k]=new[k]
            if new["functional_pass"]!=event["functional_pass"]:
                changed.append(dict(id=event["id"],trial=event["trial"],before=event["functional_pass"],
                                    after=new["functional_pass"]))
            records.append(record)
    if not records:
        raise ValueError("empty source cohort")
    report = original | dict(cohorts=summary(records),corpus_sha256=sha(corpus_path.read_bytes()),
                             verifier_sha256=hashes,
                             regraded_from=dict(records=source.name,sha256=sha(source.read_bytes()),
                                                summary_sha256=sha(source_summary.read_bytes()),
                                                source_corpus_sha256=original.get("corpus_sha256"),
                                                changed_attempts=changed))
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        log,meta = Path(temp)/"records",Path(temp)/"summary"
        log.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in records))
        meta.write_text(json.dumps(report,indent=2)+"\n")
        # Hard links fail on existing destinations even if another grader raced us.
        dest.hardlink_to(log)
        try:
            dest_summary.hardlink_to(meta)
        except Exception:
            dest.unlink()
            raise
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus",type=Path,default=V2/"data/verified.jsonl")
    p.add_argument("--source",type=Path,required=True,help="original generation JSONL and sibling summary")
    p.add_argument("--out",type=Path,required=True,help="fresh destination JSONL")
    a = p.parse_args()
    result = regrade(a.source,a.out,a.corpus)
    print(json.dumps({k:result[k] for k in ("cohorts","verifier_sha256","regraded_from")}))


if __name__=="__main__":
    main()
