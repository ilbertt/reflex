#!/usr/bin/env bash
# Run only on Boat. Base is the verified v18.1 replay scratch directory.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=${2:?absolute output path}
base=${3:?v18.1 replay directory}
[[ "$d" == /* && "$base" == /* ]]
mkdir -p "$d"
p=experiments.native_modality_v19
v=experiments/native_modality_v19
elf=$d/reflex-v19.elf
disk=$d/reflex-v19-uefi.img
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "$1" in
build)
  export REFLEX_V17_STUDENT="$base/prior/original/models/guest/guest.bin"
  export REFLEX_V18_STUDENT="$base/models/guest/guest.bin"
  export REFLEX_V19_STUDENT=${4:?frozen resident weights}
  for mode in standalone firmware fixture; do
    bash experiments/native_modality_v17/build.sh "$d/$mode" "$mode" graph19
  done
  cp "$d/standalone/reflex-v19.elf" "$elf"
  cp "$d/fixture/reflex-v19-mechanism.elf" "$d/"
  python3 -m experiments.native_modality_v17.machine.firmware --kernel "$d/firmware/reflex-v19.elf" --loader-dir "$d/loader" --out "$disk"
  sha256sum "$d"/reflex-v19*
  ;;
live)
  python3 -m "$p.guest.demo" "$elf" "$d/live"
  python3 -m "$p.guest.safety" "$elf" "$d/live" "$base/original/graph/seen/disk.raw"
  ;;
legacy)
  export REFLEX_CONTEXT_LAYOUT=graph19
  # Run all retained verification drivers against new images through their original filenames.
  mkdir -p "$d/previous"
  for suffix in .elf -mechanism.elf -uefi.img; do ln -s "$d/reflex-v19$suffix" "$d/previous/reflex-v18$suffix"; done
  export REFLEX_TEST_ELF=$elf
  python3 -m unittest discover -s tests -v
  for stage in storage demo legacy; do
    bash experiments/native_modality_v18/system.sh "$stage" "$d/previous" "$base/prior"
  done
  python3 -m experiments.native_modality_v18.storage.observed "$elf" "$base/incident" "$d/previous/flush"
  ;;
*) exit 2;;
esac
