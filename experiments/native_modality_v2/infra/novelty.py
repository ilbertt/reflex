"""Cross-tabulate held-out functional successes against supervised image identities."""
from collections import Counter
import hashlib
import json
from pathlib import Path

V2=Path(__file__).resolve().parents[1]


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def main():
    dataset=rows(V2/"data/verified.jsonl")
    practice=rows(V2/"transfer/practice.jsonl")
    refs={r["id"]:r for r in dataset}
    def images(row):
        return {row["code_sha256"],hashlib.sha256(bytes.fromhex(row["upstream_code_hex"])).hexdigest()}
    train={image for r in dataset+practice if r["split"]=="train" for image in images(r)}
    for replay in (V2/"results/feedback").glob("replay*.jsonl"):
        if not replay.name.endswith(".audit.jsonl"):
            train.update(r["code_sha256"] for r in rows(replay))
    evidence={}
    for path in sorted((V2/"results/final").glob("*.jsonl")):
        stats={}
        for event in rows(path):
            if event["trial"]!=0:
                continue
            group=stats.setdefault(event["split"],Counter())
            group["tasks"]+=1
            if event["functional_pass"]:
                group["functional_pass"]+=1
                group["outside_all_training_images"]+=int(event["code_sha256"] not in train)
                group["matches_either_reference_encoder"]+=int(event["code_sha256"] in images(refs[event["id"]]))
        evidence[path.stem]=stats
    return dict(training_image_union=len(train),checks=evidence)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=V2/"results/image-novelty.json"
    content=json.dumps(main(),indent=2,sort_keys=True)+"\n"
    if args.check:
        if path.read_text()!=content:
            raise ValueError("novelty report differs from archived attempts")
    else:
        path.write_text(content)
