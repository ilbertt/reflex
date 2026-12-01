#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cache=${REFLEX_V1_CACHE:-/tmp/reflex-v1}
py="$cache/venv/bin/python"
runs="$cache/runs"
"$py" preference.py --backbone "$cache/qwen" --adapter "$runs/step400-native" \
  --corpus dataset/verified.jsonl --attempts results/train-sample-{11,37,83}.jsonl \
  --out "$runs/preference" --steps 50
if [[ -f "$runs/preference/adapter.safetensors" ]]; then
  "$py" evaluate.py --backbone "$cache/qwen" --arm native --adapter "$runs/preference/adapter.safetensors" \
    --splits validation test held_out_family --out results/preference-eval.jsonl
fi
"$py" evaluate.py --backbone "$cache/qwen" --arm assembly --chat-baseline \
  --splits validation test held_out_family --out results/zero-shot-chat.jsonl
