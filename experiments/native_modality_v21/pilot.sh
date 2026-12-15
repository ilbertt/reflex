#!/usr/bin/env bash
# Boat only. The source staging tree contains all four worker packages.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=${1:?new absolute output path}
[[ "$d" == /* && ! -e "$d" ]]
mkdir -p "$d"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=experiments.native_modality_v21
python3 -m unittest -v "$p.test_seal" "$p.test_judge" "$p.test_generate" "$p.guest.test_student"
"${TORCH_PYTHON:?CPU PyTorch interpreter}" -m unittest -v "$p.test_pipeline"
python3 -m "$p.seal" "$d/sealed"
python3 -m "$p.corpus" exclude "$d/sealed" "$d/blocklist.json"
sha256sum "$d/sealed/manifest.json" "$d/blocklist.json"
python3 -m "$p.corpus" make "$d/blocklist.json" "$d/pilot" 1000 2
cat "$d/pilot/growth.json"
