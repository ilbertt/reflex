#!/usr/bin/env bash
# Boat. BASE is the verified v19 replay root. Requires v10/v11 .runs inputs.
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=${2:?absolute output path}
base=${3:?absolute v19 replay root}
[[ "$d" == /* && "$base" == /* ]]
mkdir -p "$d"
p=experiments.native_modality_v22.guest
elf=$d/reflex-v22.elf
fixture=$d/reflex-v22-mechanism.elf
disk=$d/reflex-v22-uefi.img
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "$1" in
build)
  "${TORCH_PYTHON:?CPU torch interpreter}" -m "$p.fit" "${4:?training file}" "$d/model"
  export REFLEX_V17_STUDENT="$base/base/prior/original/models/guest/guest.bin"
  export REFLEX_V18_STUDENT="$base/base/models/guest/guest.bin"
  export REFLEX_V19_STUDENT="$base/data/models/guest/guest.bin"
  : "${REFLEX_V21_STUDENT:?path to v21 resident weights}"
  export REFLEX_V22_STUDENT="$d/model/guest.bin"
  : "${REFLEX_V20_STUDENT:?absolute path to v20 resident weights}"
  for mode in standalone firmware fixture; do
    bash experiments/native_modality_v17/build.sh "$d/$mode" "$mode" graph22
  done
  cp "$d/standalone/reflex-v22.elf" "$elf"
  cp "$d/fixture/reflex-v22-mechanism.elf" "$fixture"
  python3 -m experiments.native_modality_v17.machine.firmware --kernel "$d/firmware/reflex-v22.elf" --loader-dir "$d/loader" --out "$disk"
  sha256sum "$elf" "$fixture" "$disk" "$d/model/guest.bin"
  ;;
test)
  "$TORCH_PYTHON" -m unittest -v "$p.test_student"
  python3 -m unittest -v experiments.native_modality_v21.guest.test_student
  python3 -m experiments.native_modality_v20.guest.cuts "$fixture" "$d/cuts"
  ;;
live)
  python3 -m "$p.live" "$elf" "$d/model/guest.bin" "${4:?guest panel}" "$d/live22"
  ;;
legacy)
  # Reuse old verifiers against the actual new kernels under compatibility names.
  prev=$d/previous19
  mkdir "$prev"
  for suffix in .elf -mechanism.elf -uefi.img; do ln -s "$d/reflex-v22$suffix" "$prev/reflex-v19$suffix"; done
  for stage in live legacy; do
    bash experiments/native_modality_v19/system.sh "$stage" "$prev" "$base/base"
  done
  ;;
*) exit 2;;
esac
