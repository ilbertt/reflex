"""Rebuild the tiny pinned reference image using NASM 2.16.03."""

import argparse
import hashlib
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE_SHA256 = {
    "uasm.asm": "2ad860a8969024ce66e9e9cce05849fa799f20c673962c1d543e4750d03a3a54",
    "constants.inc": "417913586edcc3f14fe1fe2169b33b64656d1373ec9eef423c463c498d119a7d",
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Checkout of alesha-pro/llm.asm")
    parser.add_argument("--nasm", default="nasm")
    parser.add_argument("--output", type=Path, default=HERE / "uasm.bin")
    args = parser.parse_args()
    src = args.checkout / "06-zero-app-os" / "src"
    for name, digest in SOURCE_SHA256.items():
        if hashlib.sha256((src / name).read_bytes()).hexdigest() != digest:
            parser.error(f"{name} differs from pinned revision")
    subprocess.run([args.nasm, "-I", str(src.resolve()) + "/", "-f", "bin",
                    str(HERE / "wrapper.asm"), "-o", str(args.output)], check=True)
