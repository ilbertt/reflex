#!/usr/bin/env bash
# Run in a disposable copy of the experiment on x86 Linux after generation.
set -euo pipefail
cd "$(dirname "$0")/.."
py=${REFLEX_VENV:-/tmp/reflex-venv}/bin/python
weights=${REFLEX_WEIGHTS:-/tmp/reflex-weights}
source_dir=${1:-/workspace/reflex-generations}
mkdir -p results/generations
cp "$source_dir"/*.json results/generations/
cargo build --release --locked
"$py" benchmark.py --tokenizer "$weights/tokenizer.json"
"$py" dataset/build.py --tokenizer "$weights/tokenizer.json"
curl -fsSL --retry 2 -o /tmp/reflex-zero-app-os.elf https://huggingface.co/alesha-pro/I-Deleted-Linux-ZeroApp-2B/resolve/e3dd18c9f97bda59264b8b9010fb4e5d3d2e6ede/os/zero-app-os.elf
"$py" baseline/qemu_eval.py --elf /tmp/reflex-zero-app-os.elf --out results/qemu_golden.json
"$py" baseline/qemu_eval.py --elf /tmp/reflex-zero-app-os.elf --generations results/generations --out results/qemu_generated.json
"$py" control_demo.py --output results/control.json
"$py" -m pytest -q tests | tee results/tests.txt
