#!/usr/bin/env bash
# Full measured GPU workload. Preserve outputs and record provider billing before teardown.
set -euo pipefail
cd "$(dirname "$0")/../../.."
v=experiments/native_modality_v5
export REFLEX_V5_OUT="${REFLEX_V5_OUT:-/workspace/v5-repeat}"
if [[ -e "$REFLEX_V5_OUT" ]]; then echo "Choose a fresh REFLEX_V5_OUT directory" >&2; exit 1; fi
bash "$v/infra/setup.sh"
export REFLEX_V5_PYTHON="${REFLEX_V5_PYTHON:-/tmp/reflex-v5-venv/bin/python}"
"$REFLEX_V5_PYTHON" -m experiments.native_modality_v5.relational --device cuda --out "$REFLEX_V5_OUT/relational"
bash "$v/infra/primary.sh" fit
"$REFLEX_V5_PYTHON" -m experiments.native_modality_v5.graph_study --out "$REFLEX_V5_OUT/graph" --device cuda
bash "$v/infra/evaluate.sh"
"$REFLEX_V5_PYTHON" -m experiments.native_modality_v5.paired_live "$REFLEX_V5_OUT" --out "$REFLEX_V5_OUT/paired" --device cuda
"$REFLEX_V5_PYTHON" -m experiments.native_modality_v5.profile "$REFLEX_V5_OUT" --out "$REFLEX_V5_OUT/profile.json"
"$REFLEX_V5_PYTHON" -m experiments.native_modality_v5.subgraph.study --models "$REFLEX_V5_OUT/models" --out "$REFLEX_V5_OUT/subgraph" --device cuda --seeds 42 91 137
