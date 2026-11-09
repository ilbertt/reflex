#!/usr/bin/env bash
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
EXP2="$ROOT/experiments/weight_space/experiment_2"
PY="$ROOT/experiments/weight_space/.venv/bin/python"
cd "$ROOT"
export PYTHONPATH="$EXP2:$ROOT/experiments/weight_space:$ROOT"
if [ ! -x "$PY" ]; then bash experiments/weight_space/reproduce.sh; fi

$PY -m pytest "$EXP2/tests" -q
$PY -c 'from wsp2.data import generate; generate("experiments/weight_space/experiment_2/results/data")'
$PY -m wsp2.program
for seed in 0 1 2; do
  for condition in baseline hybrid; do
    $PY -m wsp2.train --condition "$condition" --seed "$seed" --epochs 100 \
      --out "$EXP2/checkpoints/${condition}_seed${seed}.pt" \
      --history "$EXP2/results/history_${condition}_seed${seed}.json" \
      --metrics "$EXP2/results/train_${condition}_seed${seed}.json" \
      > "$EXP2/results/train_${condition}_seed${seed}.log"
    $PY -m wsp2.evaluate --checkpoint "$EXP2/checkpoints/${condition}_seed${seed}.pt" \
      --out "$EXP2/results/${condition}_seed${seed}.json" > "$EXP2/results/eval_${condition}_seed${seed}.log"
    for limit in 32 128; do
      $PY -m wsp2.train --condition "$condition" --seed "$seed" --epochs 100 --train-limit "$limit" \
        --out "$EXP2/checkpoints/${condition}_n${limit}_seed${seed}.pt" \
        --history "$EXP2/results/history_${condition}_n${limit}_seed${seed}.json" \
        --metrics "$EXP2/results/train_${condition}_n${limit}_seed${seed}.json" \
        > "$EXP2/results/train_${condition}_n${limit}_seed${seed}.log"
      $PY -m wsp2.evaluate --checkpoint "$EXP2/checkpoints/${condition}_n${limit}_seed${seed}.pt" \
        --out "$EXP2/results/${condition}_n${limit}_seed${seed}.json" \
        > "$EXP2/results/eval_${condition}_n${limit}_seed${seed}.log"
    done
  done
done
$PY -m wsp2.immediate --epochs 100 --seeds 0 1 2 > "$EXP2/results/immediate.log"
$PY -m wsp2.failures
$PY -m wsp2.summarize
