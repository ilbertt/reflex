#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cache=${REFLEX_V1_CACHE:-/tmp/reflex-v1}
py="$cache/venv/bin/python"
runs="$cache/runs"
"$py" retention.py --backbone "$cache/qwen" --assembly adapters/assembly.safetensors \
  --native adapters/native.safetensors --out results/retention.json
"$py" latency.py --backbone "$cache/qwen" --adapters adapters --out results/latency.jsonl
"$py" train.py --backbone "$cache/qwen" --arm native --resume "$runs/step400-native" \
  --corpus dataset/edits.jsonl --steps 100 --batch-size 12 --out "$runs/edit-native"
"$py" export_adapter.py "$runs/edit-native" adapters/edit.safetensors --backbone "$cache/qwen"
"$py" edit_control.py evaluate --backbone "$cache/qwen" --adapter adapters/edit.safetensors \
  --out results/edit-heldout.jsonl --splits validation test
"$py" demo.py --backbone "$cache/qwen" --out results/demo
