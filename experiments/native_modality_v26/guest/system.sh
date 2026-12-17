#!/usr/bin/env bash
# On Boat, with a staged v19 replay. Keep scratch outside the checkout.
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=${2:?absolute output directory}
base=${3:?absolute v19 baseline directory containing source and run}
[[ "$d" == /* && "$base" == /* ]]
mkdir -p "$d"
v=experiments/native_modality_v26
p=experiments.native_modality_v26
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "$1" in
core)
  abi=experiments/native_modality_v16/abi
  python3 -m "$p.guest.build" core "$d/core"
  cc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
    -I "$abi" -I "$v/guest" "$d/core/core_test.c" "$abi/vm.c" -o "$d/core/test"
  ;;
build)
  for n in 10 11; do
    dir=experiments/native_modality_v$n
    test -d "$base/source/$dir/.runs"
    if [[ ! -e "$dir/.runs" ]]; then
      mkdir "$dir/.runs"
      for input in "$base/source/$dir/.runs/"*; do ln -s "$input" "$dir/.runs/"; done
    fi
  done
  export REFLEX_V17_STUDENT="$base/run/base/prior/original/models/guest/guest.bin"
  export REFLEX_V18_STUDENT="$base/run/base/models/guest/guest.bin"
  export REFLEX_V19_STUDENT="$base/run/data/models/guest/guest.bin"
  for n in 20 21 22 23; do
    file=live$n.tgz
    mkdir -p "$d/v$n"
    if [[ ! -f "$d/v$n/$file" ]]; then
      curl -fsSL --retry 4 --proto '=https' --proto-redir '=https' \
        "https://github.com/ilbertt/reflex/releases/download/native-modality-v$n-evidence/$file" \
        -o "$d/v$n/$file.part"
      mv "$d/v$n/$file.part" "$d/v$n/$file"
    fi
    awk -v file="$file" '$2==file' "experiments/native_modality_v$n/results/SHA256SUMS" |
      (cd "$d/v$n"; sha256sum -c -)
    tar xzf "$d/v$n/$file" -C "$d/v$n" --no-same-owner model
    export "REFLEX_V${n}_STUDENT=$d/v$n/model/guest.bin"
  done
  for mode in standalone firmware fixture; do
    sed -e '3s/.*/cd ./' -e 's/graph24/graph26/g' -e 's/native_modality_v24/native_modality_v26/g' \
        experiments/native_modality_v17/build.sh | bash -s -- "$d/$mode" "$mode" graph26
  done
  cp "$d/standalone/reflex-v26.elf" "$d/"
  cp "$d/fixture/reflex-v26-mechanism.elf" "$d/"
  python3 -m experiments.native_modality_v17.machine.firmware --kernel "$d/firmware/reflex-v26.elf" \
    --loader-dir "$d/loader" --out "$d/reflex-v26-uefi.img"
  sha256sum "$d"/reflex-v26*.elf "$d"/reflex-v26-uefi.img
  ;;
regress)
  old=experiments/native_modality_v25/guest
  cc -std=c11 -O2 -Wall -Wextra -Werror -I "$d/standalone" "$old/wait_test.c" -o "$d/clock"
  "$d/clock"
  python3 -m experiments.native_modality_v25.guest.smoke "$d/reflex-v26.elf" "$d/smoke"
  python3 -m experiments.native_modality_v25.guest.reliability "$d/reflex-v26.elf" "$d/reliability" "$d/core/test"
  for suffix in .elf -mechanism.elf -uefi.img; do
    ln -s "$d/reflex-v26$suffix" "$d/reflex-v25$suffix"
  done
  export REFLEX_V23_STUDENT="$d/v23/model/guest.bin"
  for stage in test live legacy; do bash "$old/system.sh" "$stage" "$d" "$base/run"; done
  ;;
*) exit 2;;
esac
