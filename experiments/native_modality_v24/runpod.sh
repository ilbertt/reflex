#!/usr/bin/env bash
# Inside an already authorized private SSH session. No provisioning.
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${1:-}" in 7b|14b) ;; *) echo 'Choose 7b or 14b' >&2; exit 2;; esac
: "${REFLEX_LIVE_KEY:?set a private session secret}"
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DOWNLOAD_TIMEOUT=100 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
python -m pip install --disable-pip-version-check transformers==4.51.3 accelerate==1.6.0 huggingface-hub==0.36.2 safetensors
exec python -u -m experiments.native_modality_v24.service --model "$1" --port "${2:-8241}"
