#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=${REFLEX_V6_OUT:-/workspace/v6}
py=${REFLEX_V6_PYTHON:-/tmp/reflex-v6-venv/bin/python}
v5=experiments/native_modality_v5
"$py" scripts/restore_research_artifacts.py native_modality_v5 --manifest "$v5/results/artifact-manifest.json" --store "$out/cache/empty"
for stage in fit evaluate; do
  "$py" -m experiments.native_modality_v6.scheduler "$stage" --out "$out/scheduler" --device cuda
  "$py" -m experiments.native_modality_v6.binding.study --v5 "$v5/.runs/evidence" --out "$out/binding" --device cuda --stage "$stage"
done
"$py" -m experiments.native_modality_v6.binding.study --v5 "$v5/.runs/evidence" --out "$out/binding" --device cuda --stage baselines
