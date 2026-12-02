#!/usr/bin/env bash
# Run in a fresh experiment copy on the provisioned Pod after setup.sh and fetch.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
cache=${REFLEX_V1_CACHE:-/tmp/reflex-v1}
py="$cache/venv/bin/python"
runs="$cache/runs"
mkdir -p results "$runs"
for name in qwen zeroapp; do
  "$py" calibration.py --backbone "$cache/$name" --name "$name" --out "results/calibration-$name.json"
done
chosen=$("$py" -c 'import json; d=[json.load(open("results/calibration-"+n+".json")) for n in ("qwen","zeroapp")];print(max(d,key=lambda v:(v["successful"],v["assembled"],-v["parameters"]))["model"])')
if [[ "$chosen" != qwen ]]; then
  echo "This calibration selected $chosen. The published Qwen comparison requires its recorded selection." >&2
  exit 1
fi
for arm in assembly native; do
  "$py" train.py --backbone "$cache/qwen" --corpus dataset/verified.jsonl --arm "$arm" \
    --batch-size 4 --steps 100 --save-at 50 --out "$runs/pilot-$arm"
done
for arm in assembly native; do
  "$py" evaluate.py --backbone "$cache/qwen" --adapter "$runs/pilot-$arm" --arm "$arm" \
    --splits train validation --limit 12 --out "results/pilot-$arm.jsonl"
done
for arm in native assembly; do
  "$py" train.py --backbone "$cache/qwen" --corpus dataset/verified.jsonl --arm "$arm" \
    --batch-size 4 --steps 300 --save-at 250 --resume "$runs/pilot-$arm" --out "$runs/step400-$arm"
  "$py" export_adapter.py "$runs/step400-$arm" "adapters/$arm.safetensors" --backbone "$cache/qwen"
done
bash infra/evaluate_study.sh
