#!/usr/bin/env bash
# Boat only. Run after integrating the isolated packages in a private staging tree.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=${1:?new absolute path}
[[ "$d" == /* && ! -e "$d" ]]
mkdir -p "$d"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
p=experiments.native_modality_v23
: "${TORCH_PYTHON:?absolute CPU torch interpreter}"
python3 -m "$p.ladder" -v
python3 -m "$p.oracle" -v
python3 -m unittest -v "$p.test_stack"
"$TORCH_PYTHON" -m unittest -v "$p.test_network" experiments.native_modality_v22.test_model
python3 -m "$p.generate" "$d/pilot" --pilot
python3 -m "$p.generate" "$d/lab"
python3 -m "$p.project" "$d/lab"
python3 -m "$p.plans" "$d/plans"
(cd "$d" && sha256sum lab/*.json lab/fit/*.json plans/*.json > manifest.sha)
cat "$d/manifest.sha"
