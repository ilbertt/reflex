#!/usr/bin/env bash
# Boat. Arguments are absolute paths to a new run, restored v17 and guest weights.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=${2:?output}; prior=${3:?restored v17}
mkdir -p "$d"
p=experiments.native_modality_v18
v=experiments/native_modality_v18
old=experiments/native_modality_v17
elf=$d/reflex-v18.elf
disk=$d/reflex-v18-uefi.img
export PYTHON=python3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case "$1" in
build)
  export REFLEX_V17_STUDENT="$prior/original/models/guest/guest.bin"
  export REFLEX_V18_STUDENT=${4:?guest weights}
  for mode in standalone firmware fixture; do bash "$old/build.sh" "$d/$mode" "$mode" graph18; done
  cp "$d/standalone/reflex-v18.elf" "$elf"
  cp "$d/fixture/reflex-v18-mechanism.elf" "$d/"
  python3 -m experiments.native_modality_v17.machine.firmware --kernel "$d/firmware/reflex-v18.elf" --loader-dir "$d/loader" --out "$disk"
  sha256sum "$d"/reflex-v18*
  ;;
storage)
  bash "$v/storage/check.sh" "$d" | tee "$d/retention.log"
  python3 -m "$p.retention" "$elf" "$prior/media/reflex-v17.elf" "$prior/original/legacy/crash/after.raw" "$prior/observation/test.raw" "$d/retention"
  ;;
demo)
  python3 -m "$p.guest.demo" "$elf" "$d/graph"
  python3 -m experiments.native_modality_v17.guest.demo "$elf" "$d/live"
  python3 -m experiments.native_modality_v17.guest.safety "$elf" "$d/live" > "$d/safety17.json"
  ;;
legacy)
  mkdir -p "$d/legacy"
  for suf in .elf -uefi.img -mechanism.elf; do ln -sf "$d/reflex-v18$suf" "$d/legacy/reflex-v16$suf"; done
  for test in system demo legacy; do bash experiments/native_modality_v16/reproduce.sh "$test" "$d/legacy"; done
  ;;
*) exit 2;;
esac
