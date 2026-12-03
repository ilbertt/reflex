#!/usr/bin/env bash
# Full neural experiment on one provisioned GPU. Caller owns its billing and teardown.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export REFLEX_V1_CACHE="${REFLEX_V1_CACHE:-/tmp/reflex-v4-cache}"
export REFLEX_V4_OUT="${REFLEX_V4_OUT:-/workspace/v4-repeat}"
if [[ -e "$REFLEX_V4_OUT" ]]; then echo "Choose a fresh REFLEX_V4_OUT directory" >&2; exit 1; fi
v4=experiments/native_modality_v4
bash "$v4/infra/bootstrap.sh"
py="$REFLEX_V1_CACHE/venv/bin/python"
"$py" scripts/restore_research_artifacts.py native_modality_v4 --manifest "$v4/results/artifact-manifest.json"
export REFLEX_V3_CORPUS="$v4/.runs/evidence/dataset/v3-combined.jsonl"
bash "$v4/infra/screen.sh"
if "$py" "$v4/screen_metrics.py" "$REFLEX_V4_OUT/screen" --require-transfer; then
  bash "$v4/infra/transfer.sh"
  bash "$v4/infra/retention.sh"
fi
bash "$v4/infra/storage.sh" fit
enc="$REFLEX_V4_OUT/request-encoder"
model="$REFLEX_V1_CACHE/qwen7"
"$py" -m experiments.native_modality_v4.request_encoder fit --model "$model" --output "$enc"
bash "$v4/infra/storage.sh" evaluate
"$py" -m experiments.native_modality_v4.request_encoder evaluate --model "$model" --output "$enc"
"$py" -m experiments.native_modality_v4.encoder_cold --model "$model" --output "$enc"
"$py" -m experiments.native_modality_v4.effects.study --device cuda --out "$REFLEX_V4_OUT/effects"
echo "Fresh adapters, checkpoints and research records are in $REFLEX_V4_OUT"
