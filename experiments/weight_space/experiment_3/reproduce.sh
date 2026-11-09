#!/usr/bin/env bash
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel);EXP3="$ROOT/experiments/weight_space/experiment_3"
PY="$ROOT/experiments/weight_space/.venv/bin/python";cd "$ROOT"
export PYTHONPATH="$EXP3:$ROOT/experiments/weight_space/experiment_2:$ROOT"
if [ ! -x "$PY" ];then bash experiments/weight_space/reproduce.sh;fi
$PY -m pytest "$EXP3/tests" -q
$PY -m wsp3.diagnostics --epochs 10 > "$EXP3/results/diagnostics.log"
$PY -c 'from wsp3.extended import generate; generate("experiments/weight_space/experiment_3/results/data")'
$PY -m wsp3.controls > "$EXP3/results/controls.log"
for name in gru_ce full_ce output_only_ce residual_ce gated_ce residual_combined gated_combined residual_dagger;do
  mode=${name%_*};objective=${name##*_}
  for seed in 0 1 2;do
    ck="$EXP3/checkpoints/${name}_n512_seed${seed}.pt";lr=.001;if [ "$mode" = gru ];then lr=.003;fi
    $PY -m wsp3.train --mode "$mode" --objective "$objective" --seed "$seed" --epochs 50 --lr "$lr" --out "$ck" > "$EXP3/results/train_${name}_n512_seed${seed}.log"
    $PY -m wsp3.evaluate --checkpoint "$ck" --device cpu --out "$EXP3/results/${name}_n512_seed${seed}.json" > "$EXP3/results/eval_${name}_n512_seed${seed}.log"
  done
done
for limit in 64 256;do for mode in residual gated;do for seed in 0 1 2;do
  name=${mode}_combined;ck="$EXP3/checkpoints/${name}_n${limit}_seed${seed}.pt"
  $PY -m wsp3.train --mode "$mode" --objective combined --seed "$seed" --epochs 50 --lr .001 --new-limit "$limit" --out "$ck" > "$EXP3/results/train_${name}_n${limit}_seed${seed}.log"
  $PY -m wsp3.evaluate --checkpoint "$ck" --device cpu --out "$EXP3/results/${name}_n${limit}_seed${seed}.json" > "$EXP3/results/eval_${name}_n${limit}_seed${seed}.log"
done;done;done
$PY -m wsp3.failures --device cpu
$PY -m wsp3.gate_analysis --device cpu
$PY -m wsp3.summarize
