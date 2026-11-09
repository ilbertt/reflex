#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXP="$ROOT/experiments/cross_representation_distillation"
export PYTHONPATH="$EXP:$ROOT/experiments/neural_compute_machine:$ROOT"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY="$EXP/.venv/bin/python"
MODE="${1:-all}"
EPOCHS="${EPOCHS:-35}"
SEEDS="${SEEDS:-0 1 2}"
case "$MODE" in
  primary) CONDITIONS=(scratch static token latent latent_distill) ;;
  controls) CONDITIONS=(static_random static_shuffled token_shuffled) ;;
  lowdata) CONDITIONS=(scratch static latent); EPOCHS="${EPOCHS:-35}"; SEEDS="${SEEDS:-0 1 2}" ;;
  all) CONDITIONS=(scratch static token latent latent_distill static_random static_shuffled token_shuffled) ;;
  *) CONDITIONS=("$MODE") ;;
esac
for condition in "${CONDITIONS[@]}"; do
  for seed in $SEEDS; do
    suffix=""
    extra=()
    if [[ "$MODE" == lowdata ]]; then suffix="_n256"; extra=(--train-limit 256); fi
    stem="${condition}${suffix}_seed${seed}"
    ckpt="$EXP/checkpoints/$stem.pt"
    result="$EXP/results/$stem.json"
    if [[ ! -f "$result" ]]; then
      echo "=== TRAIN $stem $(date) ==="
      "$PY" -m crd.train --condition "$condition" --seed "$seed" --epochs "$EPOCHS" \
        --device cpu --out "$ckpt" "${extra[@]}"
      echo "=== EVAL $stem $(date) ==="
      "$PY" -m crd.execution --checkpoint "$ckpt" --device cpu --details --out "$result"
    else
      echo "=== SKIP existing $result ==="
    fi
  done
done
