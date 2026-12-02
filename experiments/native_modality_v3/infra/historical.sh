#!/usr/bin/env bash
# Run after setup/fetch on the dedicated pod. Outputs use a fresh experiment directory.
set -euo pipefail
cd "$(dirname "$0")/../.."
cache=${REFLEX_V1_CACHE:-/tmp/reflex-v1}
work=${REFLEX_V3_WORK:-/tmp/reflex-v3}
py="$cache/venv/bin/python"
v3=native_modality_v3
mkdir -p "$v3/results/historical" "$work/models"
for seed in 91 137; do
  model="$work/models/historical-progressive-$seed"
  if [[ ! -s "$model/adapter.pt" ]]; then
    "$py" native_modality_v2/train.py --method progressive --seed "$seed" --until 1000 \
      --corpus native_modality_v2/data/verified.jsonl --backbone "$cache/qwen" --out "$model"
  fi
  log="$v3/results/historical/progressive-$seed.jsonl"
  if [[ ! -s "${log%.jsonl}.summary.json" ]]; then
    "$py" native_modality_v2/evaluation/run.py --arm native --backbone "$cache/qwen" --adapter "$model" \
      --corpus native_modality_v2/data/verified.jsonl --splits validation test held_out_family --max-tokens 384 --out "$log"
  fi
done
