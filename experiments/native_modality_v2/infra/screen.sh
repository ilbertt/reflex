#!/usr/bin/env bash
# Run from a fresh checkout after v1 infra/setup.sh and infra/fetch.sh qwen.
set -euo pipefail
cd "$(dirname "$0")/.."
py=${REFLEX_V2_PYTHON:-/tmp/reflex-v1/venv/bin/python}
base=${REFLEX_V2_BACKBONE:-/tmp/reflex-v1/qwen}
work=${REFLEX_V2_WORK:-/tmp/reflex-v2}
mkdir -p "$work" results/validation
for method in direct progressive assembly progressive-random; do
  out="$work/$method-42-300"
  if [[ ! -f "$out/adapter.pt" ]]; then
    "$py" train.py --method "$method" --backbone "$base" --until 300 --save-at 100 \
      --token-snapshot 65000 --out "$out"
  fi
  arm=native
  if [[ "$method" == assembly ]]; then arm=assembly; fi
  for ck in step-100 token-match final; do
    adapter="$out/$ck"
    if [[ "$ck" == final ]]; then adapter="$out"; fi
    result="results/validation/$method-42-300-$ck.jsonl"
    if [[ ! -f "${result%.jsonl}.summary.json" ]]; then
      "$py" evaluation/run.py --arm "$arm" --backbone "$base" --adapter "$adapter" \
        --splits validation --max-tokens 384 --out "$result"
    fi
  done
done
