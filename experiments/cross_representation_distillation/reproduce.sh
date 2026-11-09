#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXP="$ROOT/experiments/cross_representation_distillation"
export PYTHONPATH="$EXP:$ROOT/experiments/neural_compute_machine:$ROOT"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY="$EXP/.venv/bin/python"

if [[ ! -x "$PY" ]]; then
  uv venv "$EXP/.venv" --python 3.12
  uv pip install --python "$PY" -r "$EXP/requirements.txt"
fi

"$PY" -m pytest "$ROOT/experiments/neural_compute_machine/tests" "$EXP/tests" -q
"$PY" -m crd.tasks
"$PY" -m crd.backbone --benchmark-only | tee "$EXP/results/backbone_benchmark.json"
"$PY" -m crd.backbone --device mps --batch 8
bash "$EXP/run_grid.sh" primary
bash "$EXP/run_grid.sh" controls
bash "$EXP/run_grid.sh" lowdata
"$PY" -m crd.text_baseline
for condition in latent latent_distill; do
  "$PY" -m crd.diagnostics \
    --checkpoint "$EXP/checkpoints/${condition}_seed0.pt" \
    --out "$EXP/results/${condition}_seed0.diagnostics.json"
done
"$PY" -m crd.benchmark
"$PY" - <<'PY'
import json
from ncm.rv32 import run_differential_suite
root = "experiments/cross_representation_distillation/results"
print(json.dumps(run_differential_suite(
    root + "/rv32_differential.json", generated_root=root + "/data"), indent=2))
PY
"$PY" -m crd.summarize --root "$EXP"
