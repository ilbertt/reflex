#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cache=${REFLEX_V1_CACHE:-/tmp/reflex-v1}
py="$cache/venv/bin/python"
runs="$cache/runs"
mkdir -p .runs
"$py" expand.py combine --out .runs/expanded.jsonl
for arm in native assembly; do
  "$py" train.py --backbone "$cache/qwen" --arm "$arm" --resume "$runs/step400-$arm" \
    --corpus .runs/expanded.jsonl --steps 100 --batch-size 4 --out "$runs/expanded-$arm"
  "$py" evaluate.py --backbone "$cache/qwen" --arm "$arm" --adapter "$runs/expanded-$arm" \
    --splits validation test held_out_family --out "results/expanded-$arm.jsonl"
  "$py" evaluate.py --backbone "$cache/qwen" --arm "$arm" --adapter "$runs/expanded-$arm" \
    --splits test --corpus dataset/challenge.jsonl --out "results/expanded-challenge-$arm.jsonl"
done
