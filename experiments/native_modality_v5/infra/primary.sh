#!/usr/bin/env bash
# Run from this public checkout on the experiment-owned GPU. Fit every arm before final scoring.
set -euo pipefail
cd "$(dirname "$0")/../../.."
stage=${1:?fit or evaluate}
case "$stage" in fit|evaluate) ;; *) exit 2 ;; esac
out=${REFLEX_V5_OUT:-/workspace/v5}
py=${REFLEX_V5_PYTHON:-/tmp/reflex-v5-venv/bin/python}
one() {
  local arm=$1 seed=$2 coverage=$3 label="$1-$2"
  if [[ "$coverage" != full ]]; then label+="-$coverage"; fi
  local folder="$out/models/$label" done="$out/receipts/$stage-$label"
  mkdir -p "$out/receipts"
  if [[ -f "$done" ]]; then return; fi
  "$py" -m experiments.native_modality_v5.controller "$stage" --out "$folder" --arm "$arm" --seed "$seed" --coverage "$coverage" --device cuda
  touch "$done"
  echo "Completed $stage $label"
}
for seed in 42 91 137; do
  for arm in direct interactive flat typed assembly progressive; do one "$arm" "$seed" full; done
done
for arm in direct typed assembly; do one "$arm" 42 limited; done
