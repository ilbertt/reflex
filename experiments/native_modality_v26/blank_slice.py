"""Exploratory GS1-only A on CPU. Keep the 24-case denominator across short leases."""
import argparse
import json
import time
from pathlib import Path

from .evaluate import blank
from .panel.cases import a_cases
from .service import Scorer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--seconds", type=int, default=540)
    args = parser.parse_args()
    if not 60 <= args.seconds <= 540:
        parser.error("Use a bounded lease.")
    args.arm = "gs1"
    args.variant = "normal"
    args.out.mkdir(exist_ok=True, parents=True)
    scorer = Scorer(args.port)
    started = time.monotonic()
    try:
        for case in a_cases():
            path = args.out/(case["id"]+".json")
            if path.exists():
                saved = json.loads(path.read_text())
                if saved["id"] != case["id"] or saved["arm"] != args.arm:
                    raise ValueError("Invalid previous record")
                continue
            if time.monotonic()-started >= args.seconds:
                print("Remaining cases deferred to next lease")
                return
            disk = args.out/(case["id"]+".raw")
            if disk.exists():
                raise RuntimeError("Interrupted trial: retain it and adjudicate before continuing")
            begin = time.monotonic()
            record = {"id":case["id"], "arm":args.arm, "variant":args.variant, "trace":[],
                      "execution":"guest", "scope":"exploratory CPU"}
            try:
                record["observed"] = blank(case["public"],scorer,None,args,record["trace"],disk)
            except (ValueError,RuntimeError,OSError,EOFError) as error:
                record["error"] = type(error).__name__
            record["ms"] = (time.monotonic()-begin)*1000
            with path.open("x") as stream:
                json.dump(record,stream,allow_nan=False)
            print(case["id"],record.get("error","recorded"),flush=True)
    finally:
        scorer.cancel()


if __name__ == "__main__":
    main()
