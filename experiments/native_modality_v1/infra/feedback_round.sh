#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cache=${REFLEX_V1_CACHE:-/tmp/reflex-v1}
py="$cache/venv/bin/python"
backbone="$cache/qwen"
runs="$cache/runs"
for seed in 11 37 83; do
  "$py" evaluate.py --arm native --backbone "$backbone" --adapter "$runs/step400-native" \
    --splits train --limit 72 --batch-size 16 --temperature 0.8 --seed "$seed" --training-tapes \
    --out "results/train-sample-$seed.jsonl"
done
"$py" feedback.py --attempts results/train-sample-{11,37,83}.jsonl --out results/feedback-replay.jsonl \
  --max-positives 48 --max-corrections 24 --min-failures 2 --per-prompt 2
for variant in replay control; do
  replay=()
  if [[ "$variant" == replay ]]; then replay=(--replay results/feedback-replay.jsonl); fi
  "$py" train.py --backbone "$backbone" --arm native --resume "$runs/step400-native" \
    --corpus dataset/verified.jsonl --steps 100 --batch-size 4 "${replay[@]}" --out "$runs/step500-$variant"
  "$py" evaluate.py --backbone "$backbone" --arm native --adapter "$runs/step500-$variant" \
    --splits validation test held_out_family --out "results/step500-$variant.jsonl"
done
