#!/usr/bin/env bash
# Obtain the transfer parent only from the public GitHub release.
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=${REFLEX_V5_OUT:-/workspace/v5}
py=${REFLEX_V5_PYTHON:-/tmp/reflex-v5-venv/bin/python}
v4=experiments/native_modality_v4
v5=experiments/native_modality_v5
"$py" scripts/restore_research_artifacts.py native_modality_v4 --manifest "$v4/results/artifact-manifest.json" --store "$out/cache/empty"
"$py" -m experiments.native_modality_v5.controller fit --arm typed --seed 42 --out "$out/models/typed-42-warm" --init-v4 "$v4/.runs/evidence/storage/interactive_memory-42/adapter.safetensors"
bash "$v5/infra/primary.sh" evaluate
"$py" -m experiments.native_modality_v5.controller evaluate --out "$out/models/typed-42-warm"
"$py" -m experiments.native_modality_v5.literal_queries --models "$out/models" --out "$out/literal" --device cuda
