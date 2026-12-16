#!/usr/bin/env bash
# Boat only. BASE is the verified v19 replay. Reuse released student weights.
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=${2:?new absolute output directory}
base=${3:?verified v19 replay root}
[[ "$d" == /* && "$base" == /* ]]
mkdir -p "$d"
p=experiments.native_modality_v25.guest
v=experiments/native_modality_v25/guest
elf=$d/reflex-v25.elf
fixture=$d/reflex-v25-mechanism.elf
disk=$d/reflex-v25-uefi.img
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "$1" in
build)
  export REFLEX_V17_STUDENT="$base/base/prior/original/models/guest/guest.bin"
  export REFLEX_V18_STUDENT="$base/base/models/guest/guest.bin"
  export REFLEX_V19_STUDENT="$base/data/models/guest/guest.bin"
  : "${REFLEX_V20_STUDENT:?absolute path to v20 resident weights}"
  : "${REFLEX_V21_STUDENT:?absolute path to v21 resident weights}"
  : "${REFLEX_V22_STUDENT:?absolute path to v22 resident weights}"
  : "${REFLEX_V23_STUDENT:?absolute path to v23 resident weights}"
  for mode in standalone firmware fixture; do
    # Reuse v17's asset manifest without editing a published builder.
    sed -e '3s/.*/cd ./' -e 's/graph24/graph25/g' -e 's/native_modality_v24/native_modality_v25/g' \
        experiments/native_modality_v17/build.sh | bash -s -- "$d/$mode" "$mode" graph25
  done
  cp "$d/standalone/reflex-v25.elf" "$elf"
  cp "$d/fixture/reflex-v25-mechanism.elf" "$fixture"
  python3 -m experiments.native_modality_v17.machine.firmware --kernel "$d/firmware/reflex-v25.elf" --loader-dir "$d/loader" --out "$disk"
  sha256sum "$elf" "$fixture" "$disk" "$REFLEX_V23_STUDENT"
  ;;
smoke)
  python3 -m "$p.smoke" "$elf" "$d/smoke"
  ;;
reliability)
  cc -std=c11 -O2 -Wall -Wextra -fsanitize=undefined -fno-sanitize-recover=all -I "$d/standalone" "$v/wait_test.c" -o "$d/clock"
  "$d/clock"
  abi=experiments/native_modality_v16/abi
  cc -std=c11 -O2 -Wall -Wextra -fsanitize=undefined -fno-sanitize-recover=all -I "$abi" "$v/../core_test.c" "$abi/vm.c" -o "$d/core"
  python3 -m "$p.reliability" "$elf" "$d/reliability" "$d/core"
  ;;
test)
  cc -std=c11 -O2 -Wall -fsanitize=undefined -fno-sanitize-recover=all -I "$d/standalone" "$v/store_test.c" -o "$d/store25-test"
  "$d/store25-test"
  "${TORCH_PYTHON:?CPU torch interpreter}" -m unittest -v experiments.native_modality_v23.guest.test_student
  "$TORCH_PYTHON" -m unittest -v experiments.native_modality_v22.guest.test_student
  python3 -m unittest -v experiments.native_modality_v21.guest.test_student
  python3 -m experiments.native_modality_v20.guest.cuts "$fixture" "$d/cuts"
  ;;
live)
  # Previous controller operating on this kernel, with COM2 absent.
  python3 -m experiments.native_modality_v23.guest.live "$elf" "$REFLEX_V23_STUDENT" "$d/live23"
  cmp "$d/live23/summary.json" experiments/native_modality_v23/results/guest.json
  ;;
legacy)
  prev=$d/previous19
  mkdir "$prev"
  for suffix in .elf -mechanism.elf -uefi.img; do ln -s "$d/reflex-v25$suffix" "$prev/reflex-v19$suffix"; done
  for stage in live legacy; do
    bash experiments/native_modality_v19/system.sh "$stage" "$prev" "$base/base"
  done
  ;;
pack)
  python3 -m "$p.assets" pack "$d"
  ;;
*) exit 2;;
esac
