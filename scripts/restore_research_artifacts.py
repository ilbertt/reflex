#!/usr/bin/env python3
"""Restore checksummed experiment inputs from local storage or the research release."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def download(url, output):
    # The system curl can use platform trust roots even when a separate Python
    # installation has no CA bundle. Both transports verify HTTPS certificates.
    curl = shutil.which("curl")
    if curl:
        subprocess.run([curl, "--fail", "--silent", "--show-error", "--location",
                        "--proto", "=https", "--proto-redir", "=https", "--retry", "3",
                        "--connect-timeout", "20", "--max-time", "240", "--output", str(output), url],
                       check=True)
    else:
        with urllib.request.urlopen(url,timeout=120) as source, output.open("wb") as target:
            shutil.copyfileobj(source,target)

def restore(source, dest, entry):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        tmp = Path(out.name)
    try:
        with tmp.open("wb") as stream:
            shutil.copyfileobj(source, stream, 1024*1024)
        if tmp.stat().st_size != entry["bytes"] or digest(tmp) != entry["sha256"]:
            raise ValueError(f"integrity check failed for {dest}")
        os.link(tmp, dest)  # Atomic, and refuses to replace an existing user's file.
    finally:
        tmp.unlink(missing_ok=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("groups", nargs="+", help="native_modality_v1, native_modality_v2, neural_dataflow_execution or all")
    p.add_argument("--store",type=Path,default=Path(os.environ.get("REFLEX_ARTIFACT_STORE",Path.home()/"Reflex-Archives/sync-20261202/artifacts/objects")))
    p.add_argument("--include-private",action="store_true",help="also restore private logs and checkpoints from the local object store")
    p.add_argument("--manifest",type=Path,default=ROOT/"research-archive/manifest.json",help="versioned archive manifest")
    args=p.parse_args()
    manifest=json.loads(args.manifest.read_text())
    groups={e["group"] for e in manifest["paths"].values()}
    wanted=groups if "all" in args.groups else set(args.groups)
    if wanted-groups: p.error(f"unknown group(s): {wanted-groups}")
    for group in sorted(wanted):
        missing={}
        for path, e in manifest["paths"].items():
            if e["group"]!=group or (e["private"] and not args.include_private): continue
            relative=Path(path)
            if (relative.is_absolute() or ".." in relative.parts or ".git" in relative.parts
                    or not relative.parts or relative.parts[0]!="experiments"):
                raise ValueError(f"invalid research artifact path: {path}")
            if (not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}",e["oid"])
                    or not re.fullmatch(r"[a-f0-9]{64}",e["sha256"])
                    or type(e["bytes"]) is not int or e["bytes"]<0):
                raise ValueError(f"invalid object descriptor: {path}")
            dest=ROOT/relative
            if not dest.resolve().is_relative_to(ROOT/"experiments"): raise ValueError(f"unsafe destination: {dest}")
            if dest.exists():
                if digest(dest)!=e["sha256"]: raise ValueError(f"existing file differs: {dest}")
                continue
            local=args.store/e["oid"]
            if local.is_file():
                with local.open("rb") as src: restore(src,dest,e)
            elif e["private"]:
                raise FileNotFoundError(f"private object required: {local}")
            else: missing.setdefault(e["oid"],[]).append((dest,e))
        if missing:
            asset=manifest["assets"][group]
            with tempfile.TemporaryDirectory() as d:
                pack=Path(d)/asset["name"]
                download(manifest["release"]+"/"+asset["name"],pack)
                if digest(pack)!=asset["sha256"]: raise ValueError("archive checksum mismatch")
                with tarfile.open(pack,"r:gz") as t:
                    for oid, destinations in missing.items():
                        member=t.getmember("objects/"+oid)
                        if not member.isfile(): raise ValueError("invalid archive member")
                        for dest,e in destinations:
                            with t.extractfile(member) as src: restore(src,dest,e)
        print(f"Verified and restored {group}",flush=True)

if __name__=="__main__": main()
