"""Fetch release artifacts anonymously by name, then verify every recorded byte digest."""
import argparse
import hashlib
import json
import re
import tarfile
import tempfile
from pathlib import Path

from scripts.restore_research_artifacts import download
from .bench_report import summarize
from .guest.assets import RELEASE


RESULTS = Path(__file__).parent / "results"
PILOT_TAG = "native-modality-v26-gpu-pilot-evidence"
REACTIVE_TAG = "native-modality-v26-evidence"


class EvidenceMismatch(ValueError):
    """Release data disagree with the committed evidence."""


def collect(directory, offline, *, gpu_pilot=False, reactive=False):
    directory.mkdir(exist_ok=True, parents=True)
    seen = set()
    if reactive:
        manifest = RESULTS / "reactive-a40.json"
        benchmark = json.loads(manifest.read_bytes())
        release = RELEASE.rsplit("/", 1)[0] + "/" + REACTIVE_TAG
        entries = [(benchmark["sha256"], "reactive-a40.tgz")]
    elif gpu_pilot:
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
    if reactive:
        receipt.update(tag=REACTIVE_TAG, fresh_inference=False,
                       replay=json.loads(replay_reactive(directory/"reactive-a40.tgz", manifest)))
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


def replay_reactive(archive: Path, manifest: Path) -> str:
    from .evaluate import MODELS
    from .panel.cases import b_cases
    from .reactive_audit import compare

    expected = json.loads(manifest.read_bytes())
    with tempfile.TemporaryDirectory() as work, tarfile.open(archive, "r:gz") as store:
        root = Path(work)
        allowed = {f'{arm}/{case["id"]}.json' for arm in MODELS for case in b_cases()}
        allowed.add("services.json")
        for item in store:
            if item.name not in allowed or not item.isfile() or not 0 < item.size <= 2_000_000:
                raise EvidenceMismatch("Invalid reactive record")
            allowed.remove(item.name)
            data = store.extractfile(item).read()
            if json.loads(data)["source"] != expected["source"]:
                raise EvidenceMismatch("Mixed reactive source revisions")
            target = root/item.name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(data)
        if allowed:
            raise EvidenceMismatch("Incomplete reactive archive")
        report = compare([root/arm for arm in MODELS])
        if json.loads(report) != expected["comparison"]:
            raise EvidenceMismatch("Replayed decisions disagree with published metrics")
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("--offline",action="store_true",help="Verify existing files only")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--gpu-pilot", action="store_true", help="Verify and regrade the separate A40 pilot only")
    group.add_argument("--reactive", action="store_true", help="Replay all four A40 event arms only")
    args = parser.parse_args()
    print(json.dumps(collect(args.directory,args.offline,gpu_pilot=args.gpu_pilot,reactive=args.reactive),sort_keys=True))
