"""Audit each distinct successful held-out image on three additional hidden input tapes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

V2=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(V2))
from evaluation.run import construct,read_rows
from data.benchmark import verify


def audit():
    corpus={r["id"]:r for r in read_rows(V2/"data/verified.jsonl")}
    unique={}
    cohorts={}
    for path in sorted((V2/"results/final").glob("*.jsonl")):
        passed=audited=0
        with path.open() as handle:
            for event in map(json.loads,handle):
                if not event["functional_pass"]:
                    continue
                key=event["id"]+"/"+event["code_sha256"]
                if key not in unique:
                    code,_,_=construct(event,event["arm"])
                    if hashlib.sha256(code).hexdigest()!=event["code_sha256"]:
                        raise ValueError(f"{path}: machine image differs")
                    checks=[]
                    for index in range(3):
                        seed=int(hashlib.sha256(f"v2-final-audit/{index}/{event['id']}".encode()).hexdigest()[:8],16)
                        result=verify(corpus[event["id"]],code,hidden=True,seed=seed)
                        checks.append(dict(seed=seed,passed=result["functional_pass"],frames=result["frames"],error=result.get("error")))
                    unique[key]=checks
                passed+=1
                audited+=int(all(c["passed"] for c in unique[key]))
        cohorts[path.stem]=dict(original_positive_attempts=passed,passed_all_additional_tapes=audited)
    return dict(unique_task_images=len(unique),cohorts=cohorts,checks=unique)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    res=audit()
    data=json.dumps(res,indent=2,sort_keys=True)+"\n"
    dest=V2/"results/stress.json"
    if args.check:
        if dest.read_text()!=data:
            raise ValueError("additional hidden execution checks changed")
    else:
        dest.write_text(data)
    print("Independently re-executed",res["unique_task_images"],"distinct successful task/image pairs.")
