#!/usr/bin/env bash
# Boat. Verify an independently restored evidence tree against regenerated inputs.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=${1:?new absolute output directory}
src=${2:?verified archive extraction with gen and guest23}
base=${3:?verified v19 replay directory}
old=${4:?matching v19 source checkout}
[[ "$d" == /* && "$src" == /* && "$base" == /* && "$old" == /* && ! -e "$d" ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${QEMU_ROM:?OVMF directory}" "${TORCH_PYTHON:?absolute CPU torch interpreter}"
v=experiments/native_modality_v23
p=experiments.native_modality_v23
mkdir -p "$d"
bash "$v/historical.sh" "$d/prior"
bash "$v/pilot.sh" "$d/data"
cmp "$d/data/manifest.sha" "$src/manifest.sha"
cmp "$d/prior/audit.json" "$src/audit.json"
for stage in pilot recall select; do
  python3 -m "$p.score" "$stage" "$d/data/lab" "$src/gen" "$d/$stage.json"
  cmp "$d/$stage.json" "$src/$stage.json"
done
selected=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["choice"])' "$d/select.json")
python3 -m "$p.score" final "$d/data/lab" "$src/gen" "$d/study" "$selected"
python3 -m "$p.profile" "$d/data/lab" "$src/gen/guided/lengths.json" "$d/study/profile.json"
"$TORCH_PYTHON" -m "$p.plots" "$d/study"
for f in decisions metrics profile failures; do cmp "$d/study/$f.json" "$src/study/$f.json"; done
for n in 10 11; do
  dir=experiments/native_modality_v$n
  test -d "$old/$dir/.runs"
  if [[ ! -e "$dir/.runs" ]]; then
    mkdir "$dir/.runs"
    for input in "$old/$dir/.runs/"*; do ln -s "$input" "$dir/.runs/"; done
  fi
done
for n in 20 21 22; do
  file=live$n.tgz
  mkdir "$d/v$n"
  curl -fsSL --retry 4 --proto '=https' --proto-redir '=https' \
    "https://github.com/ilbertt/reflex/releases/download/native-modality-v$n-evidence/$file" -o "$d/v$n/$file"
  grep "  $file$" experiments/native_modality_v$n/results/SHA256SUMS | (cd "$d/v$n" && sha256sum -c -)
  tar xzf "$d/v$n/$file" -C "$d/v$n" --no-same-owner model
  export "REFLEX_V${n}_STUDENT=$d/v$n/model/guest.bin"
done
for stage in build test live legacy; do
  bash "$v/guest/system.sh" "$stage" "$d/guest23" "$base"
done
for f in reflex-v23.elf reflex-v23-uefi.img model/guest.bin model/train.json model/fit.json live23/summary.json; do
  cmp "$d/guest23/$f" "$src/guest23/$f"
done
test -z "$(git status --porcelain)"
git rev-parse HEAD
