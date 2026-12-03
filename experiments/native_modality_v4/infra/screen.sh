#!/usr/bin/env bash
set -euo pipefail
v4=$(cd "$(dirname "$0")/.." && pwd)
cache=${REFLEX_V1_CACHE:-/tmp/reflex-v4-cache}
out=${REFLEX_V4_OUT:-/workspace/v4-out}
mkdir -p "$out/screen"
"$cache/venv/bin/python" "$v4/backbone.py" verify
for size in qwen qwen7; do
  "$cache/venv/bin/python" "$v4/backbone.py" infer --model "$cache/$size" --out "$out/screen/$size.jsonl"
done
"$cache/venv/bin/python" "$v4/backbone.py" verify "$out"/screen/*.jsonl
