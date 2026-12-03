#!/usr/bin/env bash
# Full fresh GPU learning and Linux CPU workloads; use a new directory and one authorized pod.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export REFLEX_V6_OUT="${REFLEX_V6_OUT:-/workspace/v6-repeat}"
if [[ -e "$REFLEX_V6_OUT" ]]; then echo "Choose a fresh REFLEX_V6_OUT directory" >&2; exit 1; fi
v=experiments/native_modality_v6
m=experiments.native_modality_v6
v5=experiments/native_modality_v5/.runs/evidence
bash "$v/infra/setup.sh"
export REFLEX_V6_PYTHON="${REFLEX_V6_PYTHON:-/tmp/reflex-v6-venv/bin/python}"
bash "$v/infra/learn.sh"
bash "$v/infra/hardware.sh"
py="$REFLEX_V6_PYTHON"
"$py" -m "$m.pool_secondary" --models "$REFLEX_V6_OUT/scheduler" --out "$REFLEX_V6_OUT/pool/linux-panel" --v5-evidence "$v5" --device cpu
"$py" -m "$m.pool_crossover" --models "$REFLEX_V6_OUT/scheduler" --out "$REFLEX_V6_OUT/pool/linux-crossover" --v5-evidence "$v5"
"$py" -m "$m.native_pool" --scheduler "$REFLEX_V6_OUT/scheduler" --v5-evidence "$v5" --out "$REFLEX_V6_OUT/native/linux-pool.json.gz"
"$py" -m "$m.binding.ground" --v5 "$v5" --out "$REFLEX_V6_OUT/grounding" --device cuda
