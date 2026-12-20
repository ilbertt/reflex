"""Fetch release artifacts anonymously by name, then verify every recorded byte digest."""
import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path

from scripts.restore_research_artifacts import download
from .bench_report import summarize
from .guest.assets import RELEASE


RESULTS = Path(__file__).parent / "results"
PILOT_TAG = "native-modality-v26-gpu-pilot-evidence"


class EvidenceMismatch(ValueError):
    """Release data disagree with the committed evidence."""


def collect(directory, offline, *, gpu_pilot=False):
    directory.mkdir(exist_ok=True, parents=True)
    seen = set()
    if gpu_pilot:
        manifest = RESULTS / "gpu-pilot.json"
        pilot = json.loads(manifest.read_bytes())
        if pilot["tag"] != PILOT_TAG or len(pilot["assets"]) != 5:
            raise EvidenceMismatch("Unexpected pilot release or asset count")
        release = RELEASE.rsplit("/", 1)[0] + "/" + PILOT_TAG
        entries = [(a["sha256"], a["name"]) for a in pilot["assets"]]
    else:
        manifest = RESULTS / "SHA256SUMS"
        release = RELEASE
        entries = [line.split() for line in manifest.read_text().splitlines()]
    for digest, name in entries:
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
                download(release+"/"+name,candidate)
            with candidate.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Digest mismatch: {name}")
            if candidate != path:
                path.hardlink_to(candidate)
        print("Verified",name,flush=True)
    if not seen:
        raise ValueError("No evidence")
    receipt = {"assets":len(seen),"manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest()}
    if gpu_pilot:
        cells = {}
        for model, prefix in (("gs1", "gpu-gs-"), ("qwen", "gpu-q-")):
            trace, = [directory/n for n in seen if n.startswith(prefix) and n.endswith(".jsonl")]
            grade = summarize(trace, partial_gpu=model == "gs1")
            # The partial grader emits tuples; JSON stores these as arrays.
            if json.loads(json.dumps(grade, allow_nan=False)) != pilot[model]:
                raise EvidenceMismatch(f"Recomputed {model} grade differs from release")
            cells[model] = len(grade["cells"])
        receipt.update(tag=PILOT_TAG, cells=cells, fresh_inference=False)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("--offline",action="store_true",help="Verify existing files only")
    parser.add_argument("--gpu-pilot", action="store_true", help="Verify and regrade the separate A40 pilot only")
    args = parser.parse_args()
    print(json.dumps(collect(args.directory,args.offline,gpu_pilot=args.gpu_pilot),sort_keys=True))
