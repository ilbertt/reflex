"""Replay v2 execution outcomes from exact generation records without model weights."""
import argparse
import json
from pathlib import Path

from run import V2, read_rows, score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus",type=Path,default=V2/"data/verified.jsonl")
    p.add_argument("records",type=Path,nargs="+")
    args = p.parse_args()
    corpus = {r["id"]:r for r in read_rows(args.corpus)}
    for path in args.records:
        count = passed = 0
        with path.open() as handle:
            for n,line in enumerate(handle,1):
                event = json.loads(line)
                row = corpus[event["id"]]
                if any(event[k]!=row[k] for k in ("prompt","family","split")):
                    raise ValueError(f"{path}:{n}: corpus diverged")
                output = {k:event[k] for k in ("ids","stop_reason","raw","source") if k in event}
                outcome = score(row,output,event["arm"],hidden=row["split"]!="train")
                for key in ("functional_pass","frames","encoded","category","valid_abi","code_sha256","behavior_pass"):
                    if outcome.get(key)!=event.get(key):
                        raise ValueError(f"{path}:{n}: replay mismatch in {key}")
                count+=1
                passed+=int(outcome["functional_pass"])
        print(f"{path.name}: reproduced {count} attempts, {passed} functional passes",flush=True)


if __name__=="__main__":
    main()
