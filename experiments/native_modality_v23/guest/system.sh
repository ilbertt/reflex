#!/usr/bin/env bash
# Boat. BASE is the verified v19 replay root. Requires v10/v11 .runs inputs.
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=${2:?absolute output path}
base=${3:?absolute v19 replay root}
[[ "$d" == /* && "$base" == /* ]]
mkdir -p "$d"
p=experiments.native_modality_v23.guest
elf=$d/reflex-v23.elf
fixture=$d/reflex-v23-mechanism.elf
disk=$d/reflex-v23-uefi.img
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "$1" in
build)
  "${TORCH_PYTHON:?CPU torch interpreter}" -m "$p.fit" "$d/model"
  export REFLEX_V17_STUDENT="$base/base/prior/original/models/guest/guest.bin"
  export REFLEX_V18_STUDENT="$base/base/models/guest/guest.bin"
  export REFLEX_V19_STUDENT="$base/data/models/guest/guest.bin"
  : "${REFLEX_V21_STUDENT:?path to v21 resident weights}"
  : "${REFLEX_V22_STUDENT:?path to v22 resident weights}"
  export REFLEX_V23_STUDENT="$d/model/guest.bin"
  : "${REFLEX_V20_STUDENT:?absolute path to v20 resident weights}"
  for mode in standalone firmware fixture; do
    bash experiments/native_modality_v17/build.sh "$d/$mode" "$mode" graph23
  done
  cp "$d/standalone/reflex-v23.elf" "$elf"
  cp "$d/fixture/reflex-v23-mechanism.elf" "$fixture"
  python3 -m experiments.native_modality_v17.machine.firmware --kernel "$d/firmware/reflex-v23.elf" --loader-dir "$d/loader" --out "$disk"
  sha256sum "$elf" "$fixture" "$disk" "$d/model/guest.bin"
  ;;
test)
  "$TORCH_PYTHON" -m unittest -v "$p.test_student"
  "$TORCH_PYTHON" -m unittest -v experiments.native_modality_v22.guest.test_student
  python3 -m unittest -v experiments.native_modality_v21.guest.test_student
  python3 -m experiments.native_modality_v20.guest.cuts "$fixture" "$d/cuts"
  ;;
live)
  python3 -m "$p.live" "$elf" "$d/model/guest.bin" "$d/live23"
  ;;
videos)
  mkdir -p "$d/videos"
  for k in {0..7}; do
    ffmpeg -threads 1 -loglevel error -framerate 6 -pattern_type glob -i "$d/live23/$k/frames/*.ppm" -vcodec libx264 -threads 1 -preset fast -crf 15 -pix_fmt yuv420p -movflags +faststart "$d/videos/direct-$k.mp4"
  done
  ;;
legacy)
  # Reuse old verifiers against the actual new kernels under compatibility names.
  prev=$d/previous19
  mkdir "$prev"
  for suffix in .elf -mechanism.elf -uefi.img; do ln -s "$d/reflex-v23$suffix" "$prev/reflex-v19$suffix"; done
  for stage in live legacy; do
    bash experiments/native_modality_v19/system.sh "$stage" "$prev" "$base/base"
  done
  ;;
*) exit 2;;
esac
