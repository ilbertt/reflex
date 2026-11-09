#!/usr/bin/env bash
# From any directory; requires macOS arm64, Python 3.12 and uv.
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
EXP="$ROOT/experiments/neural_compute_machine"
PY="$EXP/.venv/bin/python"
cd "$ROOT"
export PYTHONPATH="$EXP:$ROOT"

uv venv "$EXP/.venv" --python 3.12
uv pip install --python "$PY" -r "$EXP/requirements.txt"
$PY -m pytest "$EXP/tests" -q
$PY -m ncm.programs --out "$EXP/results/data" > "$EXP/results/generate.log"
$PY -m ncm.rv32 > "$EXP/results/rv32.log"
$PY -m ncm.benchmark > "$EXP/results/benchmark.log"
$PY -m ncm.evaluate --deterministic --out "$EXP/results/deterministic.json" > "$EXP/results/deterministic.log"

for limit in 64 256 1024; do
  for kind in ncm_attention ncm_categorical rv32; do
    for seed in 0 1 2; do
      name="${kind}_n${limit}_seed${seed}"
      extra=()
      if [ "$limit" != 1024 ]; then extra=(--train-limit "$limit"); fi
      $PY -m ncm.train --kind "$kind" --seed "$seed" --epochs 50 --device cpu \
        "${extra[@]}" --out "$EXP/checkpoints/$name.pt" > "$EXP/results/train_$name.log"
      $PY -m ncm.evaluate --checkpoint "$EXP/checkpoints/$name.pt" --device cpu \
        --out "$EXP/results/$name.json" > "$EXP/results/eval_$name.log"
    done
  done
done

$PY -m ncm.search --checkpoint "$EXP/checkpoints/ncm_attention_n1024_seed0.pt" \
  --out "$EXP/results/search_attention_registers_seed0.json" --split ood --group registers --limit 32 \
  > "$EXP/results/search_attention_registers_seed0.log"
$PY -m ncm.search --checkpoint "$EXP/checkpoints/ncm_attention_n1024_seed0.pt" \
  --out "$EXP/results/search_attention_composition_seed0.json" --split ood --group composition --limit 32 \
  > "$EXP/results/search_attention_composition_seed0.log"
if $PY -c 'import json,sys; sys.exit(not bool(json.load(open(sys.argv[1]))))' \
  "$EXP/results/search_attention_registers_seed0.distill.json"; then
  $PY -m ncm.distill --checkpoint "$EXP/checkpoints/ncm_attention_n1024_seed0.pt" \
    --searched "$EXP/results/search_attention_registers_seed0.distill.json" \
    --out "$EXP/checkpoints/ncm_attention_distilled_seed0.pt" \
    > "$EXP/results/distill_attention_seed0.log"
  $PY -m ncm.evaluate --checkpoint "$EXP/checkpoints/ncm_attention_distilled_seed0.pt" \
    --out "$EXP/results/ncm_attention_distilled_seed0.json" --device cpu --splits ood --limit 32 \
    > "$EXP/results/eval_distill_attention_seed0.log"
fi
$PY -m ncm.summarize
