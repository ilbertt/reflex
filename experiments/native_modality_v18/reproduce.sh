#!/usr/bin/env bash
# Independent replay in a fresh checkout. Provide a new absolute scratch directory.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=${1:?new absolute directory}
[[ "$d" = /* ]]
mkdir "$d"
p=experiments.native_modality_v18
v=experiments/native_modality_v18
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${TORCH_PYTHON:?Python with torch, transformers and safetensors}" "${QEMU_ROM:?OVMF directory}"
git rev-parse HEAD | tee "$d/commit"
python3 -c 'import sys; assert __debug__ and sys.version_info >= (3,11)'
url=https://github.com/ilbertt/reflex/releases/download/native-modality-v18.1-evidence
(
  cd "$d"
  while read -r hash file; do
    [[ "$file" =~ ^[a-zA-Z0-9._-]+$ ]]
    curl --retry 4 -fsSL --proto '=https' --proto-redir '=https' "$url/$file" -o "$file"
    echo "$hash  $file" | sha256sum -c -
  done < "$OLDPWD/$v/results/SHA256SUMS"
  tar xzf gpu.tgz --no-same-owner
  mkdir original
  tar xzf live.tgz --no-same-owner -C original
)
old=experiments/native_modality_v17/reproduce.sh
prior=$d/prior
bash "$old" restore "$prior"
bash "$old" inputs "$d/inputs"
mkdir "$prior/observation"
curl -fsSL --retry 4 --proto '=https' --proto-redir '=https' "${url/v18.1/v17}/rollback-observation.tar.gz" -o "$d/fault.tgz"
echo "25d5a0e4793103ef44debb844a77a84cbff98692075939df786f2eb0dbf7dc8a  $d/fault.tgz" | sha256sum -c -
tar xzf "$d/fault.tgz" -C "$prior/observation" --no-same-owner
"$TORCH_PYTHON" -m unittest -v "$p.test_graph" "$p.test_bench" "$p.test_learn"
python3 -m experiments.native_modality_v16.abi.verify --sanitize --out "$d/abi.json" > "$d/abi.log"
python3 -m "$p.bench" "$d/new.json"
cmp "$d/new.json" "$d/pairs.json"
python3 -m "$p.score" "$d/pairs.json" "$d/models" "$d/scored"
python3 -m "$p.diagnostics" "$d/pairs.json" "$d/models" "$prior/original" "$d/diagnostics.json"
python3 -m "$p.stress" "$d/pairs.json" "$d/models" "$d/stress.json"
python3 -m "$p.audit_devices" "$d/devices.json"
cmp "$d/scored/score.json" "$v/results/score.json"
cmp "$d/stress.json" "$v/results/stress.json"
cmp "$d/diagnostics.json" "$v/results/diagnostics.json"
bash "$v/system.sh" build "$d/new" "$prior" "$d/models/guest/guest.bin"
python3 -m "$p.assets" restore "$d"
for name in reflex-v18.elf reflex-v18-uefi.img; do cmp "$d/$name" "$d/new/$name"; done
export REFLEX_TEST_ELF=$d/new/reflex-v18.elf
python3 -m unittest discover -v -s tests
for mode in storage demo legacy; do bash "$v/system.sh" "$mode" "$d/new" "$prior"; done
mkdir "$d/incident"
tar xzf "$d/flush-observation.tar.gz" -C "$d/incident" --no-same-owner
python3 -m "$p.storage.observed" "$d/new/reflex-v18.elf" "$d/incident" "$d/new/flush"
python3 -m "$p.receipt" "$d"
