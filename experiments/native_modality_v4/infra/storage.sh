#!/usr/bin/env bash
# Fit all conditions before exposing panel scores. Completed stages can be resumed.
set -euo pipefail
cd "$(dirname "$0")/../../.."
cache=${REFLEX_V1_CACHE:-/tmp/reflex-v4-cache}
out=${REFLEX_V4_OUT:-/workspace/v4-out}
py=${REFLEX_V4_PYTHON:-$cache/venv/bin/python}
stage=${1:-fit}
case "$stage" in fit|evaluate) ;; *) exit 2 ;; esac
run() {
  local arm=$1 seed=$2 coverage=$3 label="$1-$2"
  if [[ "$coverage" != full ]]; then label+="-$coverage"; fi
  local path="$out/storage/$label" done="$out/receipts/$stage-$label"
  mkdir -p "$out/receipts"
  if [[ -f "$done" ]]; then return; fi
  "$py" -m experiments.native_modality_v4.controller "$stage" --arm "$arm" --seed "$seed" --coverage "$coverage" --output "$path" --device cuda
  touch "$done"
  echo "Completed $stage $label"
}
for seed in 42 91 137; do
  for arm in direct progressive assembly memory interactive interactive_memory; do
    run "$arm" "$seed" full
  done
done
for arm in direct assembly interactive_memory; do run "$arm" 42 without_date; done
