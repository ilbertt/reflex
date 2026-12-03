#!/usr/bin/env bash
# Conditional fixed-checkpoint transfer into the v1 numerical head.
set -euo pipefail
cd "$(dirname "$0")/../../.."
cache=${REFLEX_V1_CACHE:-/tmp/reflex-v4-cache}
out=${REFLEX_V4_OUT:-/workspace/v4-out}
corpus=${REFLEX_V3_CORPUS:-experiments/native_modality_v3/.runs/combined.jsonl}
py="$cache/venv/bin/python"
printf '%s  %s\n' 5a54e2b09003d9cb056e4608fe82d2a8055b2af883a256cb880912ec0b0684da "$corpus" | sha256sum -c -
"$py" experiments/native_modality_v4/screen_metrics.py "$out/screen" --require-transfer
mkdir -p "$out/transfer"
for arm in progressive assembly; do
  modality=native
  if [[ "$arm" == assembly ]]; then modality=assembly; fi
  "$py" experiments/native_modality_v2/train.py --backbone "$cache/qwen7" --corpus "$corpus" --method "$arm" --seed 42 --until 200 --out "$out/checkpoints/$arm"
  "$py" experiments/native_modality_v1/export_adapter.py "$out/checkpoints/$arm" "$out/transfer/$arm.safetensors" --backbone "$cache/qwen7"
  cp "$out/checkpoints/$arm/training.json" "$out/transfer/$arm.training.json"
  "$py" experiments/native_modality_v3/study.py evaluate --backbone "$cache/qwen7" --adapter "$out/transfer/$arm.safetensors" --corpus "$corpus" --arm "$modality" --split test --batch 4 --cap 384 --out "$out/transfer/$arm.jsonl"
done
