"""Compare saved binary programs with independent published-kernel eval160 records."""

import argparse
import json
from pathlib import Path

from run import ROOT, run


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, default=ROOT / "results/qemu_golden.json")
    p.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    p.add_argument("--encoder", type=Path, default=ROOT / "target/release/reflex-encode")
    p.add_argument("--accelerator", choices=["tcg", "kvm"], default="tcg")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    reference = json.loads(args.reference.read_text())
    report = {"reference_kernel_sha256": reference["kernel_sha256"], "applications": {}}
    for name, result in reference["applications"].items():
        rows = report["applications"][name] = {}
        for label, keys in reference["tapes"].items():
            obs = run(args.artifacts / name / "program.rabi", keys, args.encoder.resolve(), args.accelerator)
            fields = result["tapes"][label]["os"]["fields"]
            frames = obs["frames"]
            obs["matches_published_os"] = (frames[0]["pixel_hash"] == fields["h0"] and
                                           frames[-1]["pixel_hash"] == fields["hlast"] and
                                           len(frames) == int(fields["frames"]) and
                                           frames[-1]["status"] == int(fields["exit"]) and
                                           all(f["reason"] == 0 for f in frames))
            rows[label] = obs
        print(name, {k: v["matches_published_os"] for k, v in rows.items()}, flush=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    if not all(v["matches_published_os"] for app in report["applications"].values() for v in app.values()):
        raise SystemExit("whole-VM differential mismatch")
