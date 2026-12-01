"""Compare the published Zero-App OS eval160 serial oracle with saved ABI streams."""

import argparse
import hashlib
import json
import os
import re
import select
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from convert import convert
from frame import run_frame

ELF_HASH = "c400e3a87bf6e9f4f5a6b4889b6533f47c6b3790fd999f8ac246bba0cf09731f"
TAPES = {"idle": [0] * 8, "active": [2, 2, 16, 4, 0, 1, 8, 2]}


def serial_source(source):
    data = source.encode("ascii")
    if not data.endswith(b"\n"):
        data += b"\n"
    if len(data) > 32766 or any(c not in (9, 10) and not 32 <= c <= 126 for c in data):
        raise ValueError("source exceeds upstream buffer or contains invalid serial characters")
    for line in data.split(b"\n"):
        if len(line) > 511 or line.strip().upper() == b"END":
            raise ValueError("invalid serial source line length or embedded END sentinel")
    return data


def wait_for(proc, marker, seconds):
    buf = bytearray()
    deadline = time.monotonic() + seconds
    while marker not in buf:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([proc.stdout], [], [], remaining)[0]:
            raise TimeoutError(f"waiting for {marker!r}; last bytes {buf[-350:]!r}")
        chunk = os.read(proc.stdout.fileno(), 4096)
        if not chunk:
            raise ValueError(f"guest stopped: {buf[-350:]!r}")
        buf.extend(chunk)
        if len(buf) > 65536:
            raise ValueError("serial output exceeds limit")
    return buf.decode("ascii", "replace")


def send(proc, payload):
    pending = memoryview(payload)
    deadline = time.monotonic() + 10
    while pending:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([], [proc.stdin], [], remaining)[1]:
            raise TimeoutError("serial send deadline")
        n = os.write(proc.stdin.fileno(), pending[:128])
        pending = pending[n:]
        time.sleep(0.001)


def eval_os(elf, source, tape, accelerator):
    data = serial_source(source)
    args = ["qemu-system-x86_64", "-no-user-config", "-nodefaults", "-nic", "none",
            "-no-reboot", "-monitor", "none", "-display", "none", "-vga", "std",
            "-accel", accelerator, "-cpu", "max" if accelerator == "tcg" else "host",
            "-m", "128M", "-smp", "1", "-serial", "stdio", "-kernel", str(elf)]
    start = time.perf_counter()
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, bufsize=0) as proc:
        try:
            wait_for(proc, b"zero-app> ", 15)
            boot_s = time.perf_counter() - start
            send(proc, f"eval160 {len(tape)} 0 {bytes(tape).hex()}\n".encode("ascii"))
            wait_for(proc, b"EVAL_READY\n", 5)
            send(proc, data + b"END\n")
            output = wait_for(proc, b"zero-app> ", 20)
            line = next((s.strip() for s in output.splitlines() if s.startswith("EVAL_")), None)
            if not line:
                raise ValueError(f"missing eval result: {output[-250:]}")
            fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
            return dict(response=line, fields=fields, ok=line.startswith("EVAL_OK "),
                        boot_s=boot_s, serial_eval_s=time.perf_counter()-start-boot_s)
        finally:
            proc.kill()
            proc.wait()


def pixel_hash(frame):
    h = 0xCBF29CE484222325
    for (word,) in struct.iter_unpack("<I", frame.pixels):
        h = ((h ^ (word & 0xFFFFFF)) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def eval_abi(code, tape):
    state, pixels, stack = bytes(65536), None, None
    first = None
    for i, keys in enumerate(tape):
        frame = run_frame(code, state, i*1000//60, keys, pixels, stack=stack)
        state, pixels, stack = frame.state, frame.pixels, frame.stack
        if i == 0:
            first = pixel_hash(frame)
        if frame.status == 1:
            break
    return dict(h0=f"{first:016X}", hlast=f"{pixel_hash(frame):016X}",
                frames=i+1, early_exit=frame.status)


def compile_stream(source, encoder):
    with tempfile.TemporaryDirectory() as tmp:
        stream = Path(tmp) / "in.rabi"
        stream.write_bytes(convert(source))
        code = Path(tmp) / "code.bin"
        proc = subprocess.run([encoder, stream, code], capture_output=True, timeout=5)
        if proc.returncode:
            raise ValueError(proc.stderr.decode(errors="replace").strip())
        return code.read_bytes()


def compare(fields, abi):
    return (all(int(fields[k], 16) == int(abi[k], 16) for k in ("h0", "hlast"))
            and int(fields["frames"]) == abi["frames"]
            and int(fields["exit"]) == abi["early_exit"])


def run(elf, source, encoder, accelerator):
    result = {"source_sha256": hashlib.sha256(source.encode()).hexdigest(), "tapes": {}}
    try:
        code = compile_stream(source, encoder)
    except Exception as exc:
        result["abi_compile_error"] = str(exc)
        code = None
    for name, tape in TAPES.items():
        row = result["tapes"][name] = {}
        try:
            row["os"] = eval_os(elf, source, tape, accelerator)
        except Exception as exc:
            row["os_error"] = str(exc)
        if code is not None:
            try:
                row["abi"] = eval_abi(code, tape)
                if row.get("os", {}).get("ok"):
                    row["matches"] = compare(row["os"]["fields"], row["abi"])
            except Exception as exc:
                row["abi_error"] = str(exc)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--elf", required=True, type=Path)
    p.add_argument("--encoder", type=Path, default=ROOT / "target/release/reflex-encode")
    p.add_argument("--accelerator", choices=["tcg", "kvm"], default="tcg")
    p.add_argument("--generations", type=Path, help="directory of saved generation attempt JSONs, in place of golden apps")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if hashlib.sha256(args.elf.read_bytes()).hexdigest() != ELF_HASH:
        p.error("unexpected kernel digest")
    rows = {}
    version = subprocess.check_output(["qemu-system-x86_64", "--version"], text=True).splitlines()[0]
    report = dict(kernel_sha256=ELF_HASH, qemu=version, accelerator=args.accelerator,
                  backend="published x86-64 kernel eval160 vs Unicorn Reflex x86-64",
                  tapes=TAPES, applications=rows)
    if args.generations:
        inputs = [(f.stem, json.loads(f.read_text()).get("source")) for f in sorted(args.generations.glob("*.json"))]
    else:
        inputs = [(f.stem, f.read_text()) for f in sorted((ROOT / "reference/apps160").glob("*.uasm"))]
    if not inputs:
        p.error("no inputs found")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for name, source in inputs:
        rows[name] = (run(args.elf, source, args.encoder.resolve(), args.accelerator)
                      if source else {"error": "generation has no source"})
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(name, {k: v.get("matches", v.get("os_error", v.get("os", {}).get("response")))
                     for k, v in rows[name].get("tapes", {}).items()}, flush=True)
    if not args.generations and not all(
        row["tapes"][t].get("matches") is True for row in rows.values() for t in TAPES
    ):
        sys.exit("golden OS/ABI comparison failed; see recorded observations")


if __name__ == "__main__":
    main()
