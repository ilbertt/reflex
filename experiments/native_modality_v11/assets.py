"""Fetch the two self-contained boot assets and verify their published SHA-256 digests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import tempfile
from experiments.native_modality_v10.assets import digest
from scripts.restore_research_artifacts import download

TAG="native-modality-v11-evidence"
BASE=f"https://github.com/ilbertt/reflex/releases/download/{TAG}"
IMAGES={
    "reflex-v11.elf":"5042f95c6d98453d291a853d7672f9123cba3d63e9a6262ecaa5bcb9ed47067c",
    "reflex-v11-uefi.img.zst":"e1a323c2c98e9f58d478a4f318ad3a253ce88e4d377f35ef4c1e939a318ada10",
}

def fetch(directory,name):
    directory.mkdir(parents=True,exist_ok=True)
    target=directory/name
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            candidate=Path(tmp)/name
            download(BASE+"/"+name,candidate)
            if digest(candidate)!=IMAGES[name]:raise ValueError(f"{name} download hash mismatch")
            try:os.link(candidate,target)
            except FileExistsError:pass
    if digest(target)!=IMAGES[name]:raise ValueError(f"{target} hash mismatch")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--dest",required=True,type=Path)
    p.add_argument("--only",choices=IMAGES);a=p.parse_args()
    with ThreadPoolExecutor(max_workers=2) as workers:
        for result in [workers.submit(fetch,a.dest,k) for k in ([a.only] if a.only else IMAGES)]:
            result.result()
    print("Verified boot assets.")
