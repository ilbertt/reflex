#!/usr/bin/env bash
# Replays the saved generations. See infra/setup.sh for fresh GPU inference.
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
cache=${REFLEX_CACHE:-"$root/.cache"}
mkdir -p "$cache"
run=$(mktemp -d "$cache/replay.XXXXXX")
mkdir -p "$run/results/generations"
cp results/generations/*.json "$run/results/generations/"
revision=e3dd18c9f97bda59264b8b9010fb4e5d3d2e6ede
fetch() {
  local asset=$1 dest=$2
  if [[ ! -s "$dest" ]]; then
    curl -fsSL --retry 2 -o "$dest.part" "https://huggingface.co/alesha-pro/I-Deleted-Linux-ZeroApp-2B/resolve/$revision/$asset"
    mv "$dest.part" "$dest"
  fi
}
tokenizer=${REFLEX_TOKENIZER:-"$cache/tokenizer.json"}
elf=${REFLEX_OS_ELF:-"$cache/zero-app-os.elf"}
fetch tokenizer.json "$tokenizer"
fetch os/zero-app-os.elf "$elf"
if [[ -z "${REFLEX_PYTHON:-}" ]]; then
  python3 -m venv "$cache/venv"
  py="$cache/venv/bin/python"
  "$py" -m pip install -q -r requirements.txt
else
  py=$REFLEX_PYTHON
fi
if [[ $(uname -s) == Darwin && -z ${SDKROOT:-} && -d /Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk ]]; then
  export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
fi
cargo build --locked --release
cargo test --locked
"$py" -m pytest -q tests | tee "$run/results/tests.txt"
"$py" benchmark.py --tokenizer "$tokenizer" --out "$run"
"$py" dataset/build.py --root "$run" --encoder "$root/target/release/reflex-encode" --tokenizer "$tokenizer"
"$py" control_demo.py "$run/artifacts/flappy_bird/program.rabi" --output "$run/results/control.json"
"$py" mechanics.py --artifacts "$run/artifacts" --generations "$run/results/generations" --out "$run/results/mechanics.json"
"$py" bench_memory.py --artifacts "$run/artifacts" --out "$run/results/memory.json"
"$py" baseline/qemu_eval.py --elf "$elf" --out "$run/results/qemu_golden.json"
"$py" baseline/qemu_eval.py --elf "$elf" --generations "$run/results/generations" --out "$run/results/qemu_generated.json"
"$py" reference/guest/verify.py --reference "$run/results/qemu_golden.json" --artifacts "$run/artifacts" --out "$run/results/qemu_binary_guest.json"
"$py" play.py "$run/artifacts/arkanoid/program.rabi" --tape 0202100400010802 --png "$run/results/arkanoid.png"
cmp "$run/results/arkanoid.png" "$run/artifacts/arkanoid/abi.png"
cmp dataset/manifest.jsonl "$run/dataset/manifest.jsonl"
echo "Verified replay in $run"
