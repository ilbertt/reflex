#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cache=${REFLEX_V1_CACHE:-/tmp/reflex-v1}
py="$cache/venv/bin/python"
for phase in step400 plain700 views700; do
  for arm in assembly native; do
    "$py" evaluate.py --backbone "$cache/qwen" --arm "$arm" --adapter "$cache/runs/$phase-$arm" \
      --corpus dataset/blind.jsonl --splits test --limit 0 --batch-size 8 --out "results/blind-$phase-$arm.jsonl"
  done
done
"$py" verify_live_path.py --backbone "$cache/qwen" --out results/live-path.json
for arm in native assembly; do
  "$py" export_adapter.py "$cache/runs/views700-$arm" "adapters/$arm-views.safetensors" --backbone "$cache/qwen"
done
"$py" human_demo.py --backbone "$cache/qwen" --out results/human-demo
"$py" audit_challenge.py
"$py" infra/collect.py --runs "$cache/runs"
