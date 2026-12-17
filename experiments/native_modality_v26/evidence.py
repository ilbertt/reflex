"""Fetch release artifacts anonymously by name, then verify every recorded byte digest."""
import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path

from scripts.restore_research_artifacts import download
from .guest.assets import RELEASE


def collect(directory, offline):
    directory.mkdir(exist_ok=True, parents=True)
    seen = set()
    manifest = Path(__file__).parent/"results/SHA256SUMS"
    for line in manifest.read_text().splitlines():
        digest, name = line.split()
        if (not re.fullmatch(r"[a-z0-9][a-zA-Z0-9_.-]*",name) or name in seen
                or not re.fullmatch(r"[a-f0-9]{64}",digest)):
            raise ValueError("Invalid artifact manifest entry")
        seen.add(name)
        path = directory/name
        if path.is_symlink():
            raise ValueError(f"Refusing symlink: {name}")
        with tempfile.TemporaryDirectory(dir=directory) as work:
            candidate = path
            if not path.exists() and not offline:
                candidate = Path(work)/name
                download(RELEASE+"/"+name,candidate)
            with candidate.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Digest mismatch: {name}")
            if candidate != path:
                path.hardlink_to(candidate)
        print("Verified",name,flush=True)
    if not seen:
        raise ValueError("No evidence")
    return {"assets":len(seen),"manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("--offline",action="store_true",help="Verify existing files only")
    args = parser.parse_args()
    print(json.dumps(collect(args.directory,args.offline),sort_keys=True))
