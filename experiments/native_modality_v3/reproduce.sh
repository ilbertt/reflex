#!/usr/bin/env bash
# Rebuild the dataset, re-execute saved responses, and verify study summaries offline after hydration.
set -euo pipefail
cd "$(dirname "$0")"
py=${REFLEX_V3_PYTHON:-python3}
py=$("$py" -c 'import sys;print(sys.executable)')
if [[ $(uname -s) == Darwin && -z ${SDKROOT:-} && -d /Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk ]]; then
  export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
fi
"$py" ../../scripts/restore_research_artifacts.py native_modality_v1 native_modality_v2
"$py" ../../scripts/restore_research_artifacts.py native_modality_v3 --manifest results/artifact-manifest.json \
  --store "${REFLEX_V3_STORE:-$HOME/Reflex-Archives/native-modality-v3/evidence/objects}"
cargo build --release --locked --manifest-path ../native_computational_abi/Cargo.toml
cargo build --release --locked --manifest-path ../native_modality_v1/bridge/Cargo.toml
mkdir -p .runs
"$py" corpus/build.py --check --out .runs/fresh.jsonl
"$py" workbench/build.py --out .runs/workbench.jsonl
"$py" study.py freeze --new .runs/fresh.jsonl --workbench .runs/workbench.jsonl --out .runs/combined.jsonl --manifest results/corpus-manifest.json --check
# Use separate interpreters for suites with different legacy module search roots.
for suite in corpus binding workbench coverage tests; do "$py" -m pytest -q "$suite"; done
"$py" ../native_modality_v2/evaluation/replay.py --corpus ../native_modality_v2/data/verified.jsonl results/historical/*.jsonl
shopt -s nullglob
"$py" study.py replay --corpus .runs/combined.jsonl results/{validation,final,latency,secondary}/*.jsonl
"$py" -m binding.study replay --records results/binding
"$py" -m binding.challenge replay --records results/binding-challenge
"$py" infra/check_binding.py
"$py" coverage/experiment.py replay --source .runs/combined.jsonl --work .runs/coverage-replay
for folder in results/demos/*; do "$py" workbench/replay.py --corpus .runs/combined.jsonl --out "$folder"; done
"$py" workbench/requests.py --corpus .runs/combined.jsonl --out .runs/workbench-wording.jsonl
"$py" workbench/replay.py --corpus .runs/workbench-wording.jsonl --out results/wording-demo
"$py" workbench/patch_study.py replay --corpus .runs/combined.jsonl --out results/patch-study
"$py" infra/generalization.py --corpus .runs/combined.jsonl --check
"$py" infra/pack_evidence.py --check
"$py" metrics.py --check
echo "Verified Reflex v3"
