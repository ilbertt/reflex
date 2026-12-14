#!/usr/bin/env bash
# Independent Boat replay. All downloads are digest-pinned before extraction.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=${1:?new absolute scratch directory}
[[ "$d" == /* ]]
: "${TORCH_PYTHON:?absolute CPU torch interpreter}" "${QEMU_ROM:?OVMF firmware directory}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHON=python3
python3 -c 'import sys; assert __debug__ and sys.version_info>=(3,11)'
mkdir "$d"
p=experiments.native_modality_v19
v=experiments/native_modality_v19
url=https://github.com/ilbertt/reflex/releases/download
fetch() {
  local prefix=$1 name=$2 digest=$3 target=$4
  [[ "$name" =~ ^[a-zA-Z0-9._-]+$ ]]
  curl -fsSL --retry 4 --proto '=https' --proto-redir '=https' "$url/$prefix/$name" -o "$target"
  echo "$digest  $target" | sha256sum -c -
}
while read -r hash file; do
  fetch native-modality-v19-evidence "$file" "$hash" "$d/$file"
done < "$v/results/SHA256SUMS"
python3 -m "$p.audit" "$d"/*.tgz "$d/reflex-v19-images.tar.gz"
mkdir "$d/original"
for archive in live research; do
  tar xzf "$d/$archive.tgz" --no-same-owner -C "$d/original"
done
bash "$v/corpus.sh" "$d/data"
"$TORCH_PYTHON" -m unittest -v "$p.test_learn" "$p.test_correct"
for archive in models regen fresh refit; do
  tar xzf "$d/$archive.tgz" --no-same-owner -C "$d/data"
done
base=$d/base
mkdir -p "$base"/{original,incident,prior/observation}
for file in live.tgz gpu.tgz devices.json pairs.json flush-observation.tar.gz; do
  hash=$(awk -v file="$file" '$2==file {print $1}' experiments/native_modality_v18/results/SHA256SUMS)
  fetch native-modality-v18.1-evidence "$file" "$hash" "$base/$file"
done
tar xzf "$base/live.tgz" -C "$base/original" --no-same-owner
tar xzf "$base/gpu.tgz" -C "$base" --no-same-owner
tar xzf "$base/flush-observation.tar.gz" -C "$base/incident" --no-same-owner
fetch native-modality-v17-evidence rollback-observation.tar.gz 25d5a0e4793103ef44debb844a77a84cbff98692075939df786f2eb0dbf7dc8a "$base/fault.tgz"
tar xzf "$base/fault.tgz" -C "$base/prior/observation" --no-same-owner
bash experiments/native_modality_v17/reproduce.sh restore "$base/prior"
bash experiments/native_modality_v15/reproduce.sh inputs "$base/inputs"
python3 -m experiments.native_modality_v18.stress "$base/pairs.json" "$base/models" "$base/stress.json"
cmp "$base/stress.json" experiments/native_modality_v18/results/stress.json
python3 -m "$p.devices" "$base/devices.json" "$d/data/devices.json"
python3 -m "$p.score" "$d/data" "$d/data/scores"
cmp "$d/data/scores/stable.json" "$d/original/scores/stable.json"
export REFLEX_V19_STUDENT="$d/data/models/guest/guest.bin"
python3 -m "$p.assets" restore "$d"
bash "$v/system.sh" build "$d/guest19" "$base" "$REFLEX_V19_STUDENT"
for name in reflex-v19.elf reflex-v19-uefi.img; do cmp "$d/$name" "$d/guest19/$name"; done
bash "$v/system.sh" live "$d/guest19" "$base"
bash "$v/system.sh" legacy "$d/guest19" "$base"
python3 -m "$p.receipt" "$d"
