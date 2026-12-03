#!/usr/bin/env bash
# Execute the worker tests first; proceed to real competitive workloads only when they pass.
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=${REFLEX_V6_OUT:-/workspace/v6}
py=${REFLEX_V6_PYTHON:-/tmp/reflex-v6-venv/bin/python}
v5=experiments/native_modality_v5/.runs/evidence
module=experiments.native_modality_v6
mkdir -p "$out/worker" "$out/native" "$out/pool"
"$py" -m unittest -q "$module.test_worker"
"$py" -m "$module.worker_verify" --out "$out/worker/linux.json"
"$py" -m "$module.worker_os_probe" --torch-parent --out "$out/worker/linux-torch-parent.json"
selected=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' "$out/scheduler/selection.json")
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" -m "$module.pool_benchmark" --out "$out/pool/linux" --adapter "$out/scheduler/$selected/adapter.safetensors" --v5-evidence "$v5" --device cpu --trials 5
"$py" -m "$module.native_demo" --scheduler "$out/scheduler" --engine-python "$py" --out "$out/native/linux.json"
"$py" -m "$module.binding.exact" --out "$out/exact-binding" --device cuda
