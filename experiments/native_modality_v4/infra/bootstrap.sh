#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
export REFLEX_V1_CACHE="${REFLEX_V1_CACHE:-/tmp/reflex-v4-cache}"
bash experiments/native_modality_v1/infra/setup.sh
bash experiments/native_modality_v1/infra/fetch.sh qwen
url=https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/resolve/c03e6d358207e414f1eca0bb1891e29f1db0e242
model="$REFLEX_V1_CACHE/qwen7"
mkdir -p "$model"
for file in config.json generation_config.json tokenizer_config.json tokenizer.json vocab.json merges.txt model.safetensors.index.json model-0000{1,2,3,4}-of-00004.safetensors; do
  if [[ ! -s "$model/$file" ]]; then
    curl --retry 4 -fsSL "$url/$file" -o "$model/$file.partial"
    mv "$model/$file.partial" "$model/$file"
  fi
done
echo "Both pinned backbones are ready"
checks="$here/weights.sha256"
(cd "$model" && sha256sum --check "$checks")
