"""Validate the bytes in the compressed checkpoint backup against the Pod inventory."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def audit(archives, inventory):
    expected={r["path"]:r for r in inventory["checkpoints"]}
    actual={}
    for archive in archives:
        with tarfile.open(archive,mode="r|gz") as reader:
            for member in reader:
                if not member.isfile() or not member.name.endswith("/adapter.pt"):
                    continue
                name=member.name.removeprefix("./")
                if name in actual:
                    raise ValueError(f"duplicate checkpoint: {name}")
                with reader.extractfile(member) as f:
                    actual[name]=hashlib.file_digest(f,"sha256").hexdigest()
                if actual[name]!=expected[name]["sha256"] or member.size!=expected[name]["size_bytes"]:
                    raise ValueError(f"checkpoint checksum differs: {name}")
    if actual.keys()!=expected.keys():
        raise ValueError(f"missing checkpoints: {expected.keys()-actual.keys()}")
    print(f"Verified the bytes of all {len(actual)} resumable checkpoints.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives",type=Path,nargs="+")
    p.add_argument("--inventory",type=Path,default=Path(__file__).resolve().parents[1]/"results/checkpoints.json")
    a=p.parse_args()
    audit(a.archives,json.loads(a.inventory.read_text()))
