"""Fresh-process peak RSS for constructing and running one Zero-App frame."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def peak(who=resource.RUSAGE_SELF):
    # getrusage.ru_maxrss uses bytes on Darwin and KiB on Linux.
    return resource.getrusage(who).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def page(n):
    return max(4096, (n + 4095) & -4096)


def measure(arm, directory, encoder):
    initial = peak()
    # Both application pipelines and replay import the same CPU backend.
    from frame import PIXEL_BYTES, STACK_SIZE, run_frame
    after_common_import = peak()
    child = None
    assembler_maps = None
    if arm == "original":
        from reference import assemble, BSS, BSS_END, IMAGE, LIMIT
        source = (directory / "source.uasm").read_text()
        assembler_maps = page(len(IMAGE)) + page(BSS_END - BSS) + page(len(source.encode())+1) + 2*LIMIT
        code = assemble(source)
    elif arm == "abi":
        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / "out.bin"
            subprocess.run([encoder, directory / "program.rabi", output], check=True, capture_output=True)
            child = peak(resource.RUSAGE_CHILDREN)
            code = output.read_bytes()
    else:
        code = (directory / "program.bin").read_bytes()
    after_construct = peak()
    frame = run_frame(code, bytes(65536), 0, 0)
    return {
        "host_rss_bytes": {
            "initial": initial, "after_common_import": after_common_import,
            "after_construction": after_construct, "after_first_frame": peak(),
            "encoder_child": child,
        },
        "mapped_frame_guest_bytes": page(len(code)) + 4096 + 65536 + STACK_SIZE + page(PIXEL_BYTES),
        "mapped_assembler_guest_bytes": assembler_maps,
        "arena_sha256": hashlib.sha256(frame.state).hexdigest(),
        "frame_sha256": hashlib.sha256(frame.pixels).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/memory.json")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--encoder", type=Path, default=ROOT / "target/release/reflex-encode")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker", choices=("original", "abi", "replay_compiled"))
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(measure(args.worker, args.fixture, args.encoder)))
        return
    if not 1 <= args.repeats <= 100:
        parser.error("--repeats must be between 1 and 100")
    directories = [p for p in sorted(args.artifacts.iterdir())
                   if json.loads((p / "verification.json").read_text()).get("origin") == "upstream"]
    if len(directories) != 5:
        raise ValueError("expected five verified upstream fixtures")
    arms = ("original", "abi", "replay_compiled")
    samples = []
    for trial in range(args.repeats):
        for directory in directories:
            # Rotate process order across repetitions to avoid a fixed cold/warm arm.
            for i in range(len(arms)):
                arm = arms[(trial + i) % len(arms)]
                result = subprocess.run([sys.executable, __file__, "--worker", arm, "--fixture",
                                         directory, "--encoder", args.encoder], capture_output=True,
                                        text=True, check=True, timeout=15)
                samples.append({"trial": trial, "fixture": directory.name, "arm": arm, **json.loads(result.stdout)})
    for directory in directories:
        fixture = [s for s in samples if s["fixture"] == directory.name]
        if len({(s["frame_sha256"], s["arena_sha256"]) for s in fixture}) != 1:
            raise ValueError(f"{directory.name}: memory experiment trajectories diverged")
    summary = {}
    for arm in arms:
        rss = [s["host_rss_bytes"] for s in samples if s["arm"] == arm]
        summary[arm] = {k: statistics.median(v[k] for v in rss) for k in rss[0] if rss[0][k] is not None}
    import unicorn
    output = {"platform": platform.platform(), "arch": platform.machine(), "python": platform.python_version(),
              "unicorn": unicorn.__version__, "unit": "bytes", "repetitions": args.repeats,
              "aggregate": "median peak RSS over fresh process samples, 5 apps x repetitions",
              "scope": "Parent high-water marks at checkpoints. Rust child RSS is separate. "
                       "Replay loads the saved ABI image and executes one idle frame. "
                       "Guest mapped bytes are virtual and independent of host RSS.",
              "median_host_rss_bytes": summary, "samples": samples}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
