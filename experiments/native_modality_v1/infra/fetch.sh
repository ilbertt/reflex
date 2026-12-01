#!/usr/bin/env bash
set -euo pipefail
cache=${REFLEX_V1_CACHE:-/tmp/reflex-v1}
fetch() {
  local name=$1 repo=$2 rev=$3
  shift 3
  local path="$cache/$name"
  mkdir -p "$path"
  for file in "$@"; do
    if [[ ! -s "$path/$file" ]]; then
      curl -fsSL --retry 3 "https://huggingface.co/$repo/resolve/$rev/$file" -o "$path/$file.partial"
      mv "$path/$file.partial" "$path/$file"
    fi
  done
}
if [[ ${1:-both} != both && ${1:-both} != qwen ]]; then
  echo "usage: $0 [both|qwen]" >&2
  exit 2
fi
fetch qwen Qwen/Qwen2.5-Coder-1.5B-Instruct 2e1fd397ee46e1388853d2af2c993145b0f1098a \
  config.json tokenizer_config.json generation_config.json tokenizer.json vocab.json merges.txt model.safetensors &
qwen_pid=$!
if [[ ${1:-both} == both ]]; then
  fetch zeroapp alesha-pro/I-Deleted-Linux-ZeroApp-2B e3dd18c9f97bda59264b8b9010fb4e5d3d2e6ede \
    config.json tokenizer_config.json generation_config.json tokenizer.json special_tokens_map.json model.safetensors
  echo "776d8119c2a463b9d33416f4bb8f083bd9a36dfd1d9e2d14b00328bb8de5c9be  $cache/zeroapp/model.safetensors" | sha256sum -c -
fi
wait "$qwen_pid"
echo "c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8  $cache/qwen/model.safetensors" | sha256sum -c -
