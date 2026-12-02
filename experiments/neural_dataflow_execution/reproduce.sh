#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXP="$ROOT/experiments/neural_dataflow_execution"
default_python="$ROOT/experiments/cross_representation_distillation/.venv/bin/python"
if [[ ! -x "$default_python" ]]; then default_python=python3; fi
PY="${PY:-$default_python}"
export PYTHONPATH="$EXP:$ROOT/experiments/cross_representation_distillation:$ROOT/experiments/neural_compute_machine:$ROOT"
cd "$ROOT"
if [[ ${1:-} == --replay ]]; then
  "$PY" scripts/restore_research_artifacts.py neural_dataflow_execution
  "$PY" -m pytest "$EXP/tests" -q
  "$PY" -m nde.replay
  exit 0
fi
read -r -a run_seeds <<< "${SEEDS:-0 1 2}"
EPOCHS=${EPOCHS:-35}

run_eval() {
  local name="$1"; shift
  if [[ ! -f "$EXP/checkpoints/$name.pt" ]]; then
    "$PY" -m nde.train --seed "${name##*_seed}" --epochs "$EPOCHS" \
      --out "$EXP/checkpoints/$name.pt" "$@" > "$EXP/results/train_$name.log" 2>&1
  fi
  if [[ ! -f "$EXP/results/$name.json" ]]; then
    "$PY" -m nde.evaluate --checkpoint "$EXP/checkpoints/$name.pt" --details \
      --out "$EXP/results/$name.json" > "$EXP/results/eval_$name.log" 2>&1
  fi
}

if [[ ! -f "$EXP/results/oracle_interventions.json" ]]; then
  "$PY" -m nde.oracle --checkpoints \
    "$ROOT/experiments/cross_representation_distillation/checkpoints/scratch_seed0.pt" \
    "$ROOT/experiments/cross_representation_distillation/checkpoints/scratch_seed1.pt" \
    "$ROOT/experiments/cross_representation_distillation/checkpoints/scratch_seed2.pt" \
    "$ROOT/experiments/cross_representation_distillation/checkpoints/token_seed0.pt" \
    "$ROOT/experiments/cross_representation_distillation/checkpoints/token_seed1.pt" \
    "$ROOT/experiments/cross_representation_distillation/checkpoints/token_seed2.pt" \
    --out "$EXP/results/oracle_interventions.json" > "$EXP/results/oracle_interventions.log" 2>&1
fi
if [[ ! -f "$EXP/results/data/manifest.json" ]]; then
  "$PY" -m nde.tasks > "$EXP/results/generate.log" 2>&1
fi
"$PY" -m pytest "$EXP/tests" -q | tee "$EXP/results/test.log"
for seed in "${run_seeds[@]}"; do
  run_eval "df_pointer_seed$seed" --kind df_pointer
  run_eval "df_categorical_seed$seed" --kind df_categorical
done
run_eval df_pointer_no_provenance_seed0 --kind df_pointer --no-provenance
run_eval df_pointer_legacy_seed0 --kind df_pointer --immediate legacy
run_eval df_pointer_bitwise_seed0 --kind df_pointer --immediate bitwise
run_eval df_pointer_feedforward_seed0 --kind df_pointer --no-persistent
run_eval df_pointer_n64_seed0 --kind df_pointer --train-limit 64
run_eval df_pointer_n256_seed0 --kind df_pointer --train-limit 256
run_eval df_categorical_n256_seed0 --kind df_categorical --train-limit 256
run_eval df_pointer_chunk_seed0 --kind df_pointer --decoder chunk --chunk-size 8
if [[ ! -f "$EXP/results/chunk_test.json" ]]; then
  "$PY" -m nde.chunks --checkpoint "$EXP/checkpoints/df_pointer_chunk_seed0.pt" \
    --split test --out "$EXP/results/chunk_test.json" > "$EXP/results/chunk_test.log" 2>&1
fi
if [[ ! -f "$EXP/results/chunk_critical.json" ]]; then
  "$PY" -m nde.chunks --checkpoint "$EXP/checkpoints/df_pointer_chunk_seed0.pt" \
    --split critical --out "$EXP/results/chunk_critical.json" > "$EXP/results/chunk_critical.log" 2>&1
fi
"$PY" -m nde.lower > "$EXP/results/lower.log" 2>&1
"$PY" -m nde.neural_lowering --checkpoint "$EXP/checkpoints/df_pointer_seed0.pt" \
  --out "$EXP/results/neural_rv32_traces.json" > "$EXP/results/neural_rv32_traces.log" 2>&1
"$PY" -m nde.register_baseline > "$EXP/results/register_critical.log" 2>&1
"$PY" -m nde.robustness > "$EXP/results/handle_relabeling.log" 2>&1
if [[ ! -f "$EXP/results/device_benchmark.json" ]]; then
  "$PY" -m nde.benchmark > "$EXP/results/device_benchmark.log" 2>&1
fi
"$PY" -m nde.evaluate --deterministic --out "$EXP/results/deterministic.json" > "$EXP/results/deterministic.log" 2>&1
"$PY" -m nde.summarize --root experiments/neural_dataflow_execution
