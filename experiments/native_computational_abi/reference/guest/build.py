"""Rebuild the trusted frame payload runner. Requires NASM, LLD and llvm-objcopy."""

import argparse
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVISION = "31ec3af03ce17c3179488357e24adcf0b3db738e"


def build(checkout, output, nasm, ld, objcopy):
    head = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
    if head != REVISION:
        raise ValueError(f"requires pinned upstream checkout at {REVISION}")
    inputs = ["boot.asm", "avx_asm.asm", "drivers.asm", "sandbox.asm"]
    # Read each file directly from the pinned git object, independent of user edits.
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        for name in inputs + ["constants.inc", "font8x8.inc"]:
            (work / name).write_bytes(subprocess.check_output(
                ["git", "-C", checkout, "show", f"{REVISION}:06-zero-app-os/src/{name}"]))
        linker = work / "linker.ld"
        linker.write_bytes(subprocess.check_output(
            ["git", "-C", checkout, "show", f"{REVISION}:06-zero-app-os/linker.ld"]))
        objects = []
        for src in [work / name for name in inputs] + [HERE / "frame_guest.asm"]:
            obj = work / (src.stem + ".o")
            subprocess.run([nasm, "-I", str(work) + "/", "-f", "elf64", src, "-o", obj], check=True)
            objects.append(obj)
        image = work / "guest.elf64"
        subprocess.run([ld, "-m", "elf_x86_64", "-T", linker, "--gc-sections", "-s",
                        "-z", "max-page-size=0x1000", "-z", "noexecstack", *objects,
                        "-o", image], check=True)
        subprocess.run([objcopy, "-O", "elf32-i386", image, output], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("--out", type=Path, default=HERE / "guest.elf")
    p.add_argument("--nasm", default="nasm")
    p.add_argument("--ld", default="ld.lld")
    p.add_argument("--objcopy", default="llvm-objcopy")
    args = p.parse_args()
    build(args.checkout, args.out, args.nasm, args.ld, args.objcopy)
