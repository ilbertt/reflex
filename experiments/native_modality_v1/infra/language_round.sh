#!/usr/bin/env bash
# Four matched continuations from the 500-step expanded-corpus checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
cache=${REFLEX_V1_CACHE:-/tmp/reflex-v1}
py="$cache/venv/bin/python"
runs="$cache/runs"
"$py" paraphrase.py
for condition in views plain; do
  corpus=.runs/expanded.jsonl
  if [[ "$condition" == views ]]; then corpus=.runs/paraphrased.jsonl; fi
  for arm in native assembly; do
    label="$condition"700-"$arm"
    "$py" train.py --backbone "$cache/qwen" --arm "$arm" --resume "$runs/expanded-$arm" \
      --corpus "$corpus" --steps 200 --batch-size 4 --out "$runs/$label"
    "$py" evaluate.py --backbone "$cache/qwen" --arm "$arm" --adapter "$runs/$label" \
      --splits validation test held_out_family --out "results/$label.jsonl"
    "$py" evaluate.py --backbone "$cache/qwen" --arm "$arm" --adapter "$runs/$label" \
      --splits test --corpus dataset/challenge.jsonl --out "results/challenge-$label.jsonl"
  done
done
