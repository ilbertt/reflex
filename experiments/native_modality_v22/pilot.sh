#!/usr/bin/env bash
# Boat only. Run in the combined private staging checkout.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=${1:?new absolute output directory}
[[ "$d" == /* && ! -e "$d" ]]
mkdir -p "$d"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
p=experiments.native_modality_v22
python3 -m unittest -v "$p.test_seal" "$p.test_interventions"
"$TORCH_PYTHON" -m unittest -v "$p.test_model"
python3 -m "$p.seal" "$d/sealed"
sha256sum "$d/sealed/manifest.json"
python3 -m "$p.representation" "$d/sealed/private.json" "$d/host.json"
url=https://github.com/ilbertt/reflex/releases/download/native-modality-v21-evidence
curl -fsSL --retry 4 --proto '=https' --proto-redir '=https' "$url/experience21.tgz" -o "$d/experience21.tgz"
grep '  experience21.tgz$' experiments/native_modality_v21/results/SHA256SUMS | (cd "$d"; sha256sum -c -)
tar xzf "$d/experience21.tgz" -C "$d" --no-same-owner bank/experience.jsonl.gz
python3 -m "$p.data" "$d/sealed" "$d/bank/experience.jsonl.gz" "$d/data"
sha256sum "$d"/data/train/*.json "$d"/data/*.json
