#!/usr/bin/env bash
# Boat host, independent scoring and disconnected guest. Use new absolute directories.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=${2:?use an absolute output directory}
[[ $d = /* ]]
mkdir -p "$d"
p=experiments.native_modality_v17
v=experiments/native_modality_v17
old=experiments/native_modality_v16
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHON=python3
python3 -c 'import sys; assert __debug__ and sys.version_info>=(3,11)'
elf=$d/reflex-v17.elf
disk=$d/reflex-v17-uefi.img
fixture=$d/reflex-v17-mechanism.elf
base=experiments/native_modality_v11/.runs/release/reflex-v11.elf
mod(){ python3 -m "$p.$@"; }
fetch(){
  local name=$1
  curl -fsSL --retry 4 --proto '=https' --proto-redir '=https' "https://github.com/ilbertt/reflex/releases/download/native-modality-v17-evidence/$name" -o "$d/$name"
  (cd "$d"; grep "  $name$" "$OLDPWD/$v/results/SHA256SUMS" | sha256sum -c -)
}
case "$1" in
restore)
  fetch native-modality-v17-evidence.tar.gz
  mkdir "$d/original"
  tar xzf "$d/native-modality-v17-evidence.tar.gz" --no-same-owner -C "$d/original"
  mod evidence "$d/original" --verify evidence
  # The later boundary challenge is independently versioned in Git.
  cp "$v/results/stress.json" "$d/original/stress.json"
  mod assets restore --dest "$d/media"
  ;;
adapters)
  fetch reflex-v17-adapters.tar.gz
  tar xzf "$d/reflex-v17-adapters.tar.gz" --no-same-owner -C "$d"
  mod evidence "$d" --verify adapters
  ;;
inputs)
  bash "$old/reproduce.sh" inputs "$d"
  bash "$old/reproduce.sh" restore "$d/v16"
  ;;
corpus)
  prior=${3:?pass restored v16 evidence directory}
  mod corpus.v16 "$prior" > "$d/prior.json"
  mod corpus.build "$prior" "$d/data"
  python3 -m unittest "$p.corpus.test_evaluation"
  "${TORCH_PYTHON:-python3}" -m unittest "$p.train.test_decoder"
  ;;
score)
  if [[ -n ${3:-} ]]; then
    cmp "$d/data/pairs.json" "$3/data/pairs.json"
    cp -R "$3/models" "$d/"
    cp "$3/example.bin" "$d/"
  fi
  mod evaluate "$d/data/pairs.json" "$d/models" "$d/scores"
  mod repair "$d/data/pairs.json" "$d/models" "$d/repair"
  mod stress "$d"
  python3 "$v/devices.py" --out "$d/devices"
  ;;
build)
  export REFLEX_V17_STUDENT="$d/models/guest/guest.bin"
  mod guest.check "$d/data/pairs.json" "$d/models/guest" "$d/guest"
  for mode in fixture standalone firmware; do bash "$v/build.sh" "$d/$mode" "$mode"; done
  mod machine.firmware --kernel "$d/firmware/reflex-v17.elf" --loader-dir "$d/loader" --out "$disk"
  cp "$d/standalone/reflex-v17.elf" "$elf"
  cp "$d/fixture/reflex-v17-mechanism.elf" "$fixture"
  python3 -m experiments.native_modality_v10.machine.image_info --image "$elf" --firmware-image "$d/firmware/reflex-v17.elf" --out "$d/layout.json"
  mod assets pack --base "$base" --image "$elf" --disk "$disk" --metadata "$d/images.json" --archive "$d/reflex-v17-images.tar.gz"
  sha256sum "$d"/reflex-v17*
  ;;
live)
  mod guest.demo "$elf" "$d/live"
  mod guest.safety "$elf" "$d/live" > "$d/live/guest-safety.json"
  mod guest.illustrate "$elf" "$d/illustration"
  ;;
legacy)
  # The v16 harness expects these names. Every link points to a new v17 artifact.
  mkdir -p "$d/legacy"
  for suf in .elf -uefi.img -mechanism.elf; do ln -sf "$d/reflex-v17$suf" "$d/legacy/reflex-v16$suf"; done
  for test in system demo legacy; do bash "$old/reproduce.sh" "$test" "$d/legacy"; done
  ;;
audit)
  prior=${3:?pass original v17 evidence directory}
  for name in layout.json devices/devices.json devices/detail.json repair/repair.json repair/repair-detail.json live/guest-safety.json stress.json; do
    cmp "$d/$name" "$prior/$name"
  done
  mod receipt "$prior" "$d" > "$d/receipt.json"
  ;;
*) echo "Expected restore, adapters, inputs, corpus, score, build, live, legacy or audit" >&2; exit 2;;
esac
