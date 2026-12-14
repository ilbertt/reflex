#!/usr/bin/env bash
# Run build and audit on Boat, live on RunPod. All output stays outside Git.
set -euo pipefail
cd "$(dirname "$0")/../.."
pkg=experiments.native_modality_v15
v=experiments/native_modality_v15
d=experiments/native_modality_v10/.runs
base=experiments/native_modality_v11/.runs/release/reflex-v11.elf
out=${2:?use an absolute output directory}
[[ $out == /* ]]
mkdir -p "$out"
py=${PYTHON:-python3}
export REFLEX_V15_PYTHON="$py"
"$py" -c 'import sys; assert __debug__ and sys.version_info >= (3,11)'
mod(){ "$py" -m "$pkg.$@"; }
case "$1" in
restore)
  asset=native-modality-v15-evidence.tar.gz
  url=https://github.com/ilbertt/reflex/releases/download/native-modality-v15-evidence
  curl -fsSL --retry 4 --proto '=https' --proto-redir '=https' "$url/$asset" -o "$out/$asset"
  (cd "$out"; grep "  $asset$" "$OLDPWD/$v/results/SHA256SUMS" | sha256sum -c -)
  mkdir "$out/original"
  tar xzf "$out/$asset" --no-same-owner -C "$out/original"
  mod study.run - "$out/original/study" --replay
  ;;
inputs)
  "$py" scripts/restore_research_artifacts.py native_modality_v10 --manifest experiments/native_modality_v10/results/artifact-manifest.json --store "$out/store"
  "$py" -S -m experiments.native_modality_v11.assets --dest "$(dirname "$base")" --only reflex-v11.elf
  "$py" -S -m experiments.native_modality_v13.replay q8 "$base" "$d/q8" "$d/evidence/infer/layout.json"
  ;;
build)
  "$py" -m unittest "$pkg.study.test_study"
  "$py" "$v/policy/test_policy.py"
  for name in draw panels bounds; do
    cc -std=c11 -O2 -Wall -fsanitize=undefined -fno-sanitize-recover=all "$v/${name}_test.c" -o "$out/$name-test"
    "$out/$name-test"
  done
  for mode in standalone firmware fixture; do bash "$v/build.sh" "$out/$mode" "$mode"; done
  mod machine.firmware --kernel "$out/firmware/reflex-v15.elf" --loader-dir "$out/loader" --out "$out/reflex-v15-uefi.img"
  cp "$out/standalone/reflex-v15.elf" "$out/reflex-v15.elf"
  cp "$out/fixture/reflex-v15-mechanism.elf" "$out/"
  "$py" -m experiments.native_modality_v10.machine.image_info --image "$out/reflex-v15.elf" --firmware-image "$out/firmware/reflex-v15.elf" --out "$out/layout.json"
  mod assets pack --base "$base" --image "$out/reflex-v15.elf" --disk "$out/reflex-v15-uefi.img" --metadata "$out/images.json" --archive "$out/reflex-v15-images.tar.gz"
  sha256sum "$out"/reflex-v15*
  ;;
unpack)
  "$py" -c 'from pathlib import Path
import sys
from experiments.native_modality_v15.assets import restore
out=Path(sys.argv[2])
restore(Path(sys.argv[1]),out,None,out/"images.json")' "$base" "$out"
  ;;
live)
  elf="$out/reflex-v15.elf"
  mod machine.verify --image "$out/reflex-v15-mechanism.elf" --out "$out/fixture.json" --fixture
  mod machine.verify --image "$elf" --out "$out/protection.json"
  mod study.run "$elf" "$out/study"
  mod product "$elf" "$out/reflex-v15-uefi.img" "${QEMU_ROM:?provide OVMF code and variable template directory}" "$out/demos"
  mod machine.safety "$elf" "$out/demos/expenses.bin" > "$out/safety.json"
  ;;
audit)
  mod study.run - "$out/study" --replay
  if [[ -n ${3:-} ]]; then mod replay "$3" "$out"; fi
  ;;
*) echo "Expected restore, inputs, build, unpack, live or audit" >&2; exit 2;;
esac
