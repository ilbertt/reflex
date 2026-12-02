#!/usr/bin/env bash
# Rebuild strictly from tracked data in this checkout.
set -euo pipefail
cd "$(dirname "$0")"
python3 ../../scripts/restore_research_artifacts.py native_modality_v1 native_modality_v2
if [[ $(uname -s) == Darwin && -z ${SDKROOT:-} && -d /Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk ]]; then
  export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
fi
py=${REFLEX_V2_PYTHON:-python3}
py=$("$py" -c 'import sys; print(sys.executable)')
mkdir -p .cache
run=$(mktemp -d "$PWD/.cache/replay.XXXXXX")
cargo build --release --locked --manifest-path ../native_computational_abi/Cargo.toml
cargo build --release --locked --manifest-path ../native_modality_v1/bridge/Cargo.toml
(cd ../native_computational_abi && "$py" -m pytest -q tests)
"$py" -m pytest -q ../native_modality_v1/tests
"$py" -m pytest -q .
"$py" ../native_modality_v1/replay_results.py
"$py" data/build.py --check
"$py" transfer/practice.py --out "$run/transfer"
cmp "$run/transfer/practice.jsonl" transfer/practice.jsonl
cmp "$run/transfer/audit.json" transfer/audit.json
"$py" transfer/audit_overlap.py --practice transfer/practice.jsonl \
  --against ../native_modality_v1/dataset/{verified,expansion,challenge,blind}.jsonl data/verified.jsonl \
  --out "$run/overlap.json"
cmp "$run/overlap.json" transfer/overlap.json
"$py" diagnosis/analyze.py --out "$run/diagnosis"
cmp "$run/diagnosis/v1-summary.json" diagnosis/results/v1-summary.json
cmp "$run/diagnosis/v1-attempts.jsonl" diagnosis/results/v1-attempts.jsonl
for log in results/validation/*.jsonl; do
  name=$(basename "$log")
  if [[ -f results/validation-frozen/"$name" ]]; then
    "$py" evaluation/replay.py results/validation-frozen/"$name"
  else
    "$py" evaluation/replay.py "$log"
  fi
done
"$py" evaluation/replay.py results/final/*.jsonl results/latency/*.jsonl results/feedback/train-samples*.jsonl
"$py" evaluation/modify.py --replay results/modifications.jsonl
for log in results/feedback/train-samples*.jsonl; do
  name=$(basename "$log")
  target=${name/train-samples/replay}
  if [[ -f "results/feedback/$target" ]]; then
    "$py" evaluation/feedback.py --attempts "$log" --out "$run/$target" --include-corrections
    cmp "$run/$target" "results/feedback/$target"
  fi
  seed=42
  if [[ "$name" == *-91.jsonl ]]; then seed=91; fi
  "$py" evaluation/hard_cases.py --attempts "$log" --out-dir "$run/hard-cases-$seed"
  for group in hard random; do
    cmp "$run/hard-cases-$seed/$group.jsonl" "results/feedback/hard-cases-$seed/$group.jsonl"
  done
done
"$py" infra/verify_evidence.py
"$py" infra/novelty.py --check
"$py" infra/stress.py --check
"$py" diagnosis/v2_family.py --check
"$py" metrics.py --check
echo "Verified tracked v2 evidence in $run"
