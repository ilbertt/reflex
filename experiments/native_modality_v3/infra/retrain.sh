#!/usr/bin/env bash
# Run in a new GPU checkout. Write fresh results apart from the publication.
set -euo pipefail
src=$(cd "$(dirname "$0")/../../.." && pwd)
root=$(mktemp -d "${TMPDIR:-/tmp}/reflex-v3-retrain.XXXXXX")
cd "$src"
git archive HEAD experiments/native_modality_v{1,2,3} experiments/native_computational_abi scripts/restore_research_artifacts.py research-archive/manifest.json | tar xf - -C "$root"
cd "$root"
python3 scripts/restore_research_artifacts.py native_modality_v1 native_modality_v2
v3=experiments/native_modality_v3
mv "$v3/results" "$root/published-results"
mv "$v3/adapters" "$root/published-adapters"
mkdir -p "$v3/results" "$v3/.runs" "$v3/adapters"
cp "$root/published-results/corpus-manifest.json" "$v3/results/"
export REFLEX_V1_CACHE="$root/cache" REFLEX_V3_WORK="$root/work"
bash experiments/native_modality_v1/infra/setup.sh
bash experiments/native_modality_v1/infra/fetch.sh qwen
bash "$v3/infra/historical.sh"
cd "$v3"
py="$REFLEX_V1_CACHE/venv/bin/python"
"$py" corpus/build.py --check --out .runs/fresh.jsonl
"$py" workbench/build.py --out .runs/workbench.jsonl
"$py" study.py freeze --new .runs/fresh.jsonl --workbench .runs/workbench.jsonl --out .runs/combined.jsonl --manifest results/corpus-manifest.json --check
"$py" -m binding.study train --device cuda --out .runs/binding
"$py" -m binding.study evaluate --device cuda --model .runs/binding/binder.safetensors --out .runs/binding-eval --backbone "$REFLEX_V1_CACHE/qwen"
"$py" infra/run.py all
"$py" infra/after.py
"$py" infra/generalization.py --corpus .runs/combined.jsonl
"$py" metrics.py
echo "Archive $root before Pod termination; per-Pod billing must be retrieved separately."
