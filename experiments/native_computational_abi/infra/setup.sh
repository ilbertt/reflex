#!/usr/bin/env bash
# Inside the experiment-owned Linux GPU pod, after copying this experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
test -c /dev/kvm && echo "KVM device present" || echo "No KVM device"
venv=${REFLEX_VENV:-/tmp/reflex-venv}
weights=${REFLEX_WEIGHTS:-/tmp/reflex-weights}
python -m venv --system-site-packages "$venv"
"$venv/bin/python" -m pip install 'transformers==5.24.1' 'safetensors>=0.5' 'accelerate>=1.0' 'unicorn==2.1.4' pillow pytest
mkdir -p "$weights"
revision=e3dd18c9f97bda59264b8b9010fb4e5d3d2e6ede
for f in config.json generation_config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json; do
  if [[ ! -s "$weights/$f" ]]; then
    curl -fsSL --retry 2 -o "$weights/$f.part" "https://huggingface.co/alesha-pro/I-Deleted-Linux-ZeroApp-2B/resolve/$revision/$f"
    mv "$weights/$f.part" "$weights/$f"
  fi
done
cd "$weights"
echo '776d8119c2a463b9d33416f4bb8f083bd9a36dfd1d9e2d14b00328bb8de5c9be  model.safetensors' | sha256sum -c -
echo '3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81  tokenizer.json' | sha256sum -c -
cd -
"$venv/bin/python" baseline/generate.py --backend cuda --checkpoint "$weights" --out "${1:-/workspace/reflex-generations}"
