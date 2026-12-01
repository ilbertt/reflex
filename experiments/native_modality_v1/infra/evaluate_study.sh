#!/usr/bin/env bash
# Run after both arms reach 400 steps. These cohorts are fixed independently of outputs.
set -euo pipefail
cd "$(dirname "$0")/.."
cache=${REFLEX_V1_CACHE:-/tmp/reflex-v1}
py="$cache/venv/bin/python"
backbone="$cache/qwen"
runs="$cache/runs"
evaluate(){
  local label=$1 arm=$2 adapter=$3
  shift 3
  local adapter_flag=()
  if [[ "$adapter" != none ]]; then adapter_flag=(--adapter "$adapter"); fi
  "$py" evaluate.py --backbone "$backbone" --arm "$arm" "${adapter_flag[@]}" --out "results/$label.jsonl" "$@"
}
for arm in native assembly; do
  evaluate "step250-$arm" "$arm" "$runs/step400-$arm/step-250" --splits validation --limit 12
  evaluate "step400-$arm" "$arm" "$runs/step400-$arm" --splits validation test held_out_family
  evaluate "challenge-$arm" "$arm" "$runs/step400-$arm" --splits test --corpus dataset/challenge.jsonl
done
evaluate zero-shot assembly none --splits validation test held_out_family
evaluate step400-unconstrained native "$runs/step400-native" --unconstrained --splits validation test held_out_family
"$py" train.py --backbone "$backbone" --arm native --init random --steps 100 --batch-size 4 \
  --corpus dataset/verified.jsonl --out "$runs/random-native"
evaluate random100 native "$runs/random-native" --splits train validation --limit 12
