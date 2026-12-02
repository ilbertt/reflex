"""Blind overlap check. Compare frozen program images and structural fingerprints."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

FROZEN = "21813cd3d761b9f3a1b9997c13775e5e2697095e9d817dd24604754f9f08d31c"
HERE = Path(__file__).resolve().parent


def signatures(row):
    words=row["native"]
    # Strip register identities, address constants, target names and all integer
    # magnitudes. Collapse the entire varint to one placeholder regardless of size.
    typed=[]
    for word in words:
        if 384<=word<512:
            continue
        if 256<=word<384:
            typed.append("integer")
        elif 80<=word<96:
            typed.append("r32")
        elif 96<=word<112:
            typed.append("r64")
        elif 128<=word<144:
            typed.append("base")
        elif 144<=word<=160:
            typed.append("index")
        elif 161<=word<=164:
            typed.append("scale")
        elif 513<=word<=768:
            typed.append("handle")
        elif 801<=word<=803:
            typed.append("region")
        else:
            typed.append(word)
    return {"machine":row["code_sha256"],
            "prompt_sha256":hashlib.sha256(row["prompt"].encode()).hexdigest(),
            "typed_shape":tuple(typed),
            "opcode_sequence":tuple(x for x in words if 1<=x<=44)}


def audit(practice,files):
    if hashlib.sha256(practice.read_bytes()).hexdigest()!=FROZEN:
        raise ValueError("practice corpus must match the precommitted design fingerprint")
    keys=("machine","typed_shape","opcode_sequence","prompt_sha256")
    frozen=[signatures(json.loads(line)) for line in practice.read_text().splitlines() if line]
    wanted={k:{r[k] for r in frozen} for k in keys}
    checks=[]
    for path in files:
        counts=Counter()
        observed=Counter()
        for line in path.read_text().splitlines():
            if not line:
                continue
            row=json.loads(line)
            split=row["split"]
            counts[split]+=1
            for kind,key in signatures(row).items():
                if key in wanted[kind]:
                    observed[(split,kind)]+=1
        checks.append(dict(file="/".join(path.resolve().parts[-3:]),dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           splits={s:{"n":n,**{k:observed[s,k] for k in keys}} for s,n in sorted(counts.items())}))
    return dict(practice_sha256=FROZEN,practice_rows=len(frozen),practice_distinct={k:len(v) for k,v in wanted.items()},checks=checks)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--practice",type=Path,default=HERE/"practice.jsonl")
    p.add_argument("--against",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    result=audit(args.practice,args.against)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    if any(v[k] for c in result["checks"] for v in c["splits"].values() for k in result["practice_distinct"]):
        raise ValueError("overlap detected; review aggregate audit")
