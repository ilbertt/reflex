#!/usr/bin/env bash
# Inside the GPU image in pod.json, with the tracked checkout available on disk.
# Fresh run outputs are kept apart from the publication and its verification data.
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
dest=$(mktemp -d "${TMPDIR:-/tmp}/reflex-v2-retrain.XXXXXX")
mkdir -p "$dest/experiments"
(cd "$src/.." && tar -cf - --exclude=target --exclude=.runs --exclude=.cache --exclude=__pycache__ \
  --exclude=.pytest_cache native_computational_abi native_modality_v1 native_modality_v2) |
  tar -xf - -C "$dest/experiments"
cd "$dest/experiments/native_modality_v2"
# Move only the freshly copied published evidence out of the study's output path.
mv results "$dest/published-results"
mv adapters "$dest/published-adapters"
mkdir -p results adapters
cp -R "$dest/published-adapters/historical" adapters/
export REFLEX_V1_CACHE="$dest/cache" REFLEX_V2_WORK="$dest/checkpoints"
export REFLEX_V2_BACKBONE="$REFLEX_V1_CACHE/qwen" REFLEX_V2_PYTHON="$REFLEX_V1_CACHE/venv/bin/python"
echo "Fresh GPU experiment directory: $dest"
bash ../native_modality_v1/infra/setup.sh
bash ../native_modality_v1/infra/fetch.sh qwen
bash infra/screen.sh
for phase in primary extensions final; do "$REFLEX_V2_PYTHON" infra/study.py "$phase"; done
"$REFLEX_V2_PYTHON" infra/demonstrate.py
"$REFLEX_V2_PYTHON" infra/collect.py --root "$REFLEX_V2_WORK"
echo "Save $dest and its checkpoints before deleting the Pod."
