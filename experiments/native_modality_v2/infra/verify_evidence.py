"""Cross-check exported rows, artifacts and successful demonstrations in a new kernel."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

V2=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(V2.parent),str(V2),str(V2/"evaluation"),str(V2.parent/"native_modality_v1")]
from modeling import ANCHOR_NAMES, read_inference_adapter
from native_path import link, wire
from edit_control import apply_words
from data.benchmark import verify
from native_modality_v1.terminal import Session
from kernel import Op


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def frames(session,path,work):
    saved=list(map(json.loads,path.read_text().splitlines()))
    replay=session.steps([r["keys"] for r in saved],work)
    fields=("frame","keys","status","arena_sha256","pixel_sha256")
    if len(replay)!=len(saved) or any(r[k]!=s[k] for r,s in zip(replay,saved) for k in fields):
        raise ValueError(f"{path}: frame replay disagrees")


def main():
    res=V2/"results"
    inv=read(res/"checkpoints.json")
    for record in inv["exports"]:
        p=V2/record["path"]
        if digest(p)!=record["sha256"]:
            raise ValueError("adapter checksum differs")
        saved=read_inference_adapter(p)
        if saved["spec"]["settings"]["arm"]=="native" and set(saved.get("anchors",{}))!=set(ANCHOR_NAMES):
            raise ValueError("native adapter lacks anchors")
    rows={r["id"]:r for r in map(json.loads,(V2/"data/verified.jsonl").read_text().splitlines())}
    passed=0
    for report in sorted((res/"demos").glob("*/verification.json")):
        d=read(report)
        if not d["functional_pass"]:
            continue
        folder=report.parent
        attempt=read(folder/"new/attempt.json")
        words=attempt["generation"]["ids"]
        if wire.from_symbols(words)!=(folder/"new/program.rabi").read_bytes() or link(words)!=(folder/"new/program.bin").read_bytes():
            raise ValueError("archived IDs, stream and machine image disagree")
        if not verify(rows[d["id"]],link(words))["functional_pass"]:
            raise ValueError("fresh kernel verification failed")
        with tempfile.TemporaryDirectory() as temp:
            work=Path(temp)
            session=Session(work/"audit.sqlite")
            # This entry point explicitly replays archived integer IDs.
            recorded=SimpleNamespace(generate=lambda *args,**kwargs:[attempt["generation"]])
            args=SimpleNamespace(backbone="replay",adapter="saved-ids",max_tokens=attempt["max_tokens"],
                                 a=attempt["initial_a"],b=attempt["initial_b"],
                                 writable_offset=attempt["writable_grant"][0],writable_bytes=attempt["writable_grant"][1])
            session.new(recorded,attempt["prompt"],args,work/"program")
            frames(session,folder/"new/frames.jsonl",work)
            version=session.request(Op.OBSERVE).version
            for key in ("inspection","modification"):
                edit=apply_words(session,d[key]["generated_ids"],version)
                if any(edit[k]!=d[key][k] for k in ("ok","applied","before","after","version")):
                    raise ValueError("archived edit no longer reproduces")
            rejected=apply_words(session,d["modification"]["generated_ids"],version)
            if rejected["ok"] or rejected["applied"]:
                raise ValueError("stale edit unexpectedly succeeded")
            frames(session,folder/"resume/frames.jsonl",work)
        passed+=1
    if not passed:
        raise ValueError("missing successful live demonstration evidence")
    print(f"Verified {len(inv['exports'])} adapters and {passed} archived application demonstrations.")


if __name__=="__main__":
    main()
