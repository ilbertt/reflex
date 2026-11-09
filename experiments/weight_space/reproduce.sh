#!/usr/bin/env bash
# Run from any directory. Requires macOS arm64, Python 3.12, uv, and no GPU.
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
EXP="$ROOT/experiments/weight_space"
PY="$EXP/.venv/bin/python"
cd "$ROOT"
export PYTHONPATH="$EXP:$ROOT"

uv venv "$EXP/.venv" --python 3.12
uv pip install --python "$PY" -r "$EXP/requirements.txt"
$PY -m pytest "$EXP/tests" -q
$PY -c 'from weight_space.dataset import generate_dataset; generate_dataset("experiments/weight_space/results/data")'
$PY -m weight_space.program
$PY -m weight_space.controls

for seed in 0 1 2; do
  for condition in baseline hybrid; do
    $PY -m weight_space.train --condition "$condition" --seed "$seed" --epochs 30 \
      --out "$EXP/checkpoints/${condition}_seed${seed}.pt" \
      --history "$EXP/results/history_${condition}_seed${seed}.json" \
      > "$EXP/results/train_${condition}_seed${seed}.log"
    $PY -m weight_space.evaluate --checkpoint "$EXP/checkpoints/${condition}_seed${seed}.pt" \
      --out "$EXP/results/${condition}_seed${seed}.json" \
      > "$EXP/results/eval_${condition}_seed${seed}.log"
    for limit in 16 64; do
      $PY -m weight_space.train --condition "$condition" --seed "$seed" --epochs 30 --train-limit "$limit" \
        --out "$EXP/checkpoints/${condition}_n${limit}_seed${seed}.pt" \
        --history "$EXP/results/history_${condition}_n${limit}_seed${seed}.json" \
        > "$EXP/results/train_${condition}_n${limit}_seed${seed}.log"
      $PY -m weight_space.evaluate --checkpoint "$EXP/checkpoints/${condition}_n${limit}_seed${seed}.pt" \
        --out "$EXP/results/${condition}_n${limit}_seed${seed}.json" \
        > "$EXP/results/eval_${condition}_n${limit}_seed${seed}.log"
    done
  done
done

$PY -m weight_space.train --condition baseline --seed 0 --epochs 30 --exclude-partial \
  --out "$EXP/checkpoints/repair_original.pt" --history "$EXP/results/history_repair_original.json" \
  > "$EXP/results/train_repair_original.log"
$PY -m weight_space.repair > "$EXP/results/repair.log"
$PY -m weight_space.track_b --epochs 100 --seeds 0 1 2 > "$EXP/results/track_b.log"
$PY -m weight_space.summarize
