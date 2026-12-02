"""Verify every resumable model in an independently retrieved optimizer archive."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

V3=Path(__file__).resolve().parents[1]
def main(archive,inventory):
    expected={r["path"]:r for r in json.loads(inventory.read_text())["checkpoints"]}
    seen=set()
    with tarfile.open(archive,mode="r|gz") as reader:
        for member in reader:
            if not member.isfile() or not member.name.endswith("/adapter.pt"):continue
            key=member.name.removeprefix("./")
            if key not in expected or key in seen:raise ValueError(f"unlisted or duplicated checkpoint: {key}")
            seen.add(key)
            with reader.extractfile(member) as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
            if (digest,member.size)!=(expected[key]["sha256"],expected[key]["size"]):
                raise ValueError(f"checkpoint differs from the original Pod: {key}")
    if seen!=expected.keys():raise ValueError(f"missing checkpoints: {expected.keys()-seen}")
    print("Verified",len(seen),"resumable model checkpoints from the private archive.")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path)
    p.add_argument("--inventory",type=Path,default=V3/"results/checkpoints.json")
    a=p.parse_args();main(a.archive,a.inventory)
