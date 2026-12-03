#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
cache=${REFLEX_V1_CACHE:-/tmp/reflex-v4-cache}
out=${REFLEX_V4_OUT:-/workspace/v4-out}
for arm in progressive assembly; do
  mode=native
  if [[ "$arm" == assembly ]]; then mode=assembly; fi
  "$cache/venv/bin/python" experiments/native_modality_v4/transfer_panel.py --arm "$mode" --backbone "$cache/qwen7" --adapter "$out/transfer/$arm.safetensors" --out "$out/transfer/$arm.retention.jsonl"
done
