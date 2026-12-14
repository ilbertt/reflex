#!/usr/bin/env bash
# Boat. GPU samples are immutable inputs to the replay. See study/TEXT.md for inference.
set -euo pipefail
cd "$(dirname "$0")/../.."
pkg=experiments.native_modality_v16
v=experiments/native_modality_v16
prior=experiments/native_modality_v15
base=experiments/native_modality_v11/.runs/release/reflex-v11.elf
out=${2:?use an absolute output directory}
[[ $out == /* ]]
mkdir -p "$out"
export PYTHON=python3 REFLEX_V16_PYTHON=python3 OPENBLAS_NUM_THREADS=1
python3 -c 'import sys; assert __debug__ and sys.version_info >= (3,11)'
mod(){ python3 -m "$pkg.$@"; }
elf=$out/reflex-v16.elf
disk=$out/reflex-v16-uefi.img
fixture=$out/reflex-v16-mechanism.elf
case "$1" in
restore)
  asset=native-modality-v16-evidence.tar.gz
  url=https://github.com/ilbertt/reflex/releases/download/native-modality-v16-evidence
  curl -fsSL --retry 4 --proto '=https' --proto-redir '=https' "$url/$asset" -o "$out/$asset"
  (cd "$out"; grep "  $asset$" "$OLDPWD/$v/results/SHA256SUMS" | sha256sum -c -)
  mkdir "$out/original"
  tar xzf "$out/$asset" --no-same-owner -C "$out/original"
  python3 -m experiments.native_modality_v15.study.run - "$out/original/legacy/study" --replay
  mod assets restore --dest "$out/restored"
  ;;
inputs)
  bash "$prior/reproduce.sh" inputs "$out"
  ;;
check)
  python3 "$v/abi/verify.py" --sanitize --out "$out/abi.json"
  cc -std=c11 -O2 -fPIC -shared "$v/abi/vm.c" -o "$out/vm.so"
  mod study.oracle "$out/vm.so" > "$out/oracle.json"
  python3 -m unittest "$pkg.study.test_study" experiments.native_modality_v15.study.test_study
  mod native.fit > "$out/weights.h"
  cmp "$out/weights.h" "$v/native/weights.h"
  python3 "$prior/policy/test_policy.py"
  cc -std=c11 -O2 -Wall -fsanitize=undefined -fno-sanitize-recover=all "$v/storage/store_test.c" -o "$out/store-test"
  "$out/store-test" | tee "$out/store-test.log"
  cc -std=c11 -O2 -Wall -fsanitize=undefined -fno-sanitize-recover=all "$v/storage/barriers_test.c" -o "$out/barriers-test"
  "$out/barriers-test" | tee "$out/barriers-test.log"
  ;;
score)
  features=${3:?provide archived features root}
  for name in small coder; do mod study.score "$features/$name" > "$out/$name-score.json"; done
  mod native.evaluate "$features" "$out/native"
  ;;
build)
  for mode in fixture standalone firmware; do bash "$v/build.sh" "$out/$mode" "$mode"; done
  mod machine.firmware --kernel "$out/firmware/reflex-v16.elf" --loader-dir "$out/loader" --out "$disk"
  cp "$out/standalone/reflex-v16.elf" "$elf"
  cp "$out/fixture/reflex-v16-mechanism.elf" "$fixture"
  python3 -m experiments.native_modality_v10.machine.image_info --image "$elf" --firmware-image "$out/firmware/reflex-v16.elf" --out "$out/layout.json"
  mod assets pack --base "$base" --image "$elf" --disk "$disk" --metadata "$out/images.json" --archive "$out/reflex-v16-images.tar.gz"
  sha256sum "$out"/reflex-v16*
  ;;
system)
  mod machine.verify --image "$fixture" --out "$out/fixture.json" --fixture
  mod machine.verify --image "$elf" --out "$out/protection.json"
  mod abi.schedule "$elf" "$out/schedule"
  mod abi.context_test "$elf" "$out"
  mod storage.crash "$elf" "$out/crash"
  ;;
demo)
  mod study.demo "$elf" "$out/demo"
  mod machine.firmware_disk "$out" "${QEMU_ROM:?provide OVMF ROM directory}"
  ;;
legacy)
  mkdir -p "$out/legacy"
  python3 -m experiments.native_modality_v15.study.run "$elf" "$out/legacy/study"
  python3 -m experiments.native_modality_v15.product "$elf" "$disk" "${QEMU_ROM:?provide OVMF ROM directory}" "$out/legacy/demos"
  mod machine.safety "$elf" "$out/legacy/demos/expenses.bin" > "$out/safety.json"
  ;;
audit)
  python3 -m experiments.native_modality_v15.study.run - "$out/legacy/study" --replay
  mod study.receipt "${3:?provide original evidence directory}" "$out" > "$out/receipt.json"
  ;;
*) echo "Expected restore, inputs, check, score, build, system, demo, legacy or audit" >&2; exit 2;;
esac
