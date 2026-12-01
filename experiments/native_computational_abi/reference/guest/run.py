"""Run a saved RABI program in a diskless x86 VM. Uses only Python's standard library."""

import argparse
import hashlib
import json
import os
import select
import struct
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GUEST = HERE / "guest.elf"
GUEST_HASH = "a6e83cef02ce7b121318f6ac1f7c74b77a064d365fcd6b6cd790c03d95b84967"
RECORD = struct.Struct("<5Q")


def exact(pipe, size, deadline):
    data = bytearray()
    while len(data) < size:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([pipe], [], [], remaining)[0]:
            raise TimeoutError("VM wall-clock deadline")
        chunk = os.read(pipe.fileno(), size - len(data))
        if not chunk:
            raise ValueError(f"short VM reply, got {len(data)} of {size} bytes")
        data.extend(chunk)
    return bytes(data)


def run(stream, tape, encoder, accelerator="tcg"):
    if accelerator not in ("tcg", "kvm") or not 1 <= len(tape) <= 256 or any(k not in range(32) for k in tape):
        raise ValueError("invalid backend, input bits or tape length")
    if hashlib.sha256(GUEST.read_bytes()).hexdigest() != GUEST_HASH:
        raise ValueError("unexpected binary-only guest image")
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        code = work / "linked.bin"
        start = time.perf_counter_ns()
        subprocess.run([encoder, stream, code], check=True, stdout=subprocess.DEVNULL, timeout=5)
        body = code.read_bytes()
        if not 1 <= len(body) <= 65536:
            raise ValueError("expected a linked x86 image of at most 64 KiB")
        # QEMU's read-only ROM loader supplies a supervisor-only boot object.
        (work / "payload.bin").write_bytes(struct.pack("<4sII256s", b"RVM0", len(body),
                                                       len(tape), bytes(tape)) + body)
        vm_start = time.perf_counter_ns()
        args = ["qemu-system-x86_64", "-no-user-config", "-nodefaults", "-nic", "none",
                "-no-reboot", "-monitor", "none", "-display", "none", "-vga", "std",
                "-accel", accelerator, "-cpu", "host" if accelerator == "kvm" else "max",
                "-m", "128M", "-smp", "1", "-serial", "stdio", "-kernel", str(GUEST),
                "-device", "loader,file=payload.bin,addr=0x07000000,force-raw=on"]
        rows = []
        with subprocess.Popen(args, cwd=work, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              bufsize=0) as vm:
            try:
                if exact(vm.stdout, 4, time.monotonic()+15) != b"RBGO":
                    raise ValueError("guest rejected the input object")
                ready = time.perf_counter_ns()
                deadline = time.monotonic() + 5 + len(tape) / 5
                for keys in tape:
                    reason, vector, status, pixel_hash, ns = RECORD.unpack(exact(vm.stdout, RECORD.size, deadline))
                    rows.append(dict(keys=keys, reason=reason, vector=vector, status=status,
                                     pixel_hash=f"{pixel_hash:016X}", guest_execution_ns=ns))
                    if reason != 0 or status != 0:
                        break
                done = time.perf_counter_ns()
            finally:
                if vm.poll() is None:
                    vm.kill()
                vm.wait()
    return dict(accelerator=accelerator, guest_sha256=GUEST_HASH,
                linked_sha256=hashlib.sha256(body).hexdigest(),
                link_and_input_setup_ns=vm_start-start, vm_boot_ns=ready-vm_start,
                frame_roundtrip_ns=done-ready, frames=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stream", type=Path)
    p.add_argument("--keys", default="0000000000000000", help="one hex byte per frame, at most 256")
    p.add_argument("--accelerator", choices=["tcg", "kvm"], default="tcg")
    p.add_argument("--encoder", type=Path, default=ROOT / "target/release/reflex-encode")
    args = p.parse_args()
    print(json.dumps(run(args.stream.resolve(), bytes.fromhex(args.keys), args.encoder.resolve(),
                         args.accelerator), indent=2))
