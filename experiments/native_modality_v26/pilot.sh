#!/usr/bin/env bash
# On an already authorized Linux GPU only. This never provisions infrastructure.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
action=${1:?prepare, benchmark or serve}
model=${2:?0.8B or 14b}
work=${REFLEX_STAGE:?absolute scratch directory}
[[ "$work" == /* && "$work" != / ]]
case "$model" in 0.8B|2B|4B|14b) ;; *) exit 2 ;; esac
duration=${REFLEX_SECONDS:-900}
[[ "$duration" =~ ^[0-9]+$ && "$duration" -ge 1 && "$duration" -le 1200 ]]
export HF_HOME="$work/weights" PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
p=experiments.native_modality_v26
py="$work/$model/bin/python"
if [[ "$action" == prepare ]]; then
  mkdir -p "$work"
  if [[ "$model" == 14b ]]; then
    python3 -m venv --system-site-packages "$work/$model"
    "$py" -m pip install transformers==4.51.3 accelerate==1.6.0 huggingface-hub==0.36.2 safetensors
  else
    python3 -m venv "$work/$model"
    gs1=5fd603679c45762ac5f80de4a2c5a8809b0f4e37
    "$py" -m pip install "git+https://github.com/bigai-nlco/GS1.git@$gs1"
  fi
  "$py" -m pip freeze > "$work/$model.dependencies"
  "$py" - "$model" <<'PY'
import sys, time
import torch
from huggingface_hub import snapshot_download
from experiments.native_modality_v24.service import MODELS as qwen
from experiments.native_modality_v26.gs1_provider import MODELS as gs
assert torch.cuda.is_available()
name = sys.argv[1]
model, rev = (qwen if name == '14b' else gs)[name][:2]
start = time.monotonic()
snapshot_download(repo_id=model, revision=rev,
                  allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja', '*.model'])
print('download_seconds',time.monotonic()-start)
PY
  exit
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "$action" in
benchmark)
  exec timeout -k 15 "$duration" "$py" -m "$p.benchmark" "${3:?new jsonl}" --model "$model"
  ;;
serve)
  : "${REFLEX_LIVE_KEY:?fresh loopback secret required}"
  exec timeout -k 15 "$duration" "$py" -m "$p.service" --model "$model" --seconds "$duration" --port "${3:-8261}"
  ;;
*) exit 2 ;;
esac
