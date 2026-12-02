#!/usr/bin/env bash
# Two independent process starts per arm under deterministic CUDA training.
set -euo pipefail
cd "$(dirname "$0")/.."
cache=${REFLEX_V1_CACHE:-/tmp/reflex-v1}
work=${1:-"$cache/deterministic"}
py="$cache/venv/bin/python"
mkdir -p "$work" results/reproduction
for replicate in reference repeat; do
  for arm in assembly native; do
    "$py" train.py --deterministic --backbone "$cache/qwen" --corpus dataset/verified.jsonl \
      --arm "$arm" --steps 100 --batch-size 4 --out "$work/$replicate/$arm" >"$work/$replicate-$arm.log" 2>&1
    "$py" evaluate.py --backbone "$cache/qwen" --arm "$arm" --adapter "$work/$replicate/$arm" \
      --splits train validation --limit 12 --out "$work/$replicate/$arm.jsonl"
  done
done
mkdir -p "$work/links/models" "$work/links/results"
for arm in native assembly; do
  ln -s "$work/reference/$arm" "$work/links/models/pilot-$arm"
  ln -s "$work/reference/$arm.jsonl" "$work/links/results/pilot-$arm.jsonl"
done
"$py" infra/compare_rerun.py --original-runs "$work/links/models" --original-results "$work/links/results" \
  --rerun "$work/repeat" --out results/reproduction/deterministic-comparison.json --require-identical
evidence=results/reproduction/deterministic
mkdir -p "$evidence"
for replicate in reference repeat; do
  for arm in assembly native; do
    cp "$work/$replicate/$arm/training.json" "$evidence/$replicate-$arm-training.json"
    cp "$work/$replicate/$arm.jsonl" "$evidence/$replicate-$arm.jsonl"
  done
done
(cd "$work" && sha256sum reference/*/adapter.pt repeat/*/adapter.pt) > "$evidence/checkpoints.sha256"
