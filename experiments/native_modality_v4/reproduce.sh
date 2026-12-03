#!/usr/bin/env bash
# Run from a clone using the v1 Python requirements and a current Rust toolchain.
set -euo pipefail
cd "$(dirname "$0")/../.."
# Match the inherited v3 build on Macs with the pre-27 linker.
if [[ $(uname -s) == Darwin && -z ${SDKROOT:-} && -d /Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk ]]; then
  export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
fi
v4=experiments/native_modality_v4
py=${REFLEX_V4_PYTHON:-python3}
py=$("$py" -c 'import sys;print(sys.executable)')
data="$v4/.runs/evidence"
"$py" scripts/restore_research_artifacts.py native_modality_v4 --manifest "$v4/results/artifact-manifest.json" --store "${REFLEX_V4_STORE:-$v4/.runs/objects}"
cargo build --release --locked --manifest-path experiments/native_computational_abi/Cargo.toml
cargo build --release --locked --manifest-path experiments/native_modality_v1/bridge/Cargo.toml
"$py" -m pytest -q "$v4"
"$py" -m experiments.native_modality_v4.corpus.audit --records "$v4/.runs/rebuilt-teachers.json" --out "$v4/.runs/corpus-receipt.json" >/dev/null
cmp "$v4/.runs/rebuilt-teachers.json" "$data/dataset/storage-teachers.json"
cmp "$v4/.runs/corpus-receipt.json" "$v4/corpus/receipt.json"
"$py" -m experiments.native_modality_v4.corpus.negative_controls --out "$v4/.runs/negative-receipt.json" >/dev/null
cmp "$v4/.runs/negative-receipt.json" "$v4/corpus/negative_receipt.json"
"$py" "$v4/backbone.py" verify "$data"/screen/*.jsonl
"$py" experiments/native_modality_v3/study.py replay --corpus "$data/dataset/v3-combined.jsonl" "$data/transfer/progressive.jsonl" "$data/transfer/assembly.jsonl"
for method in progressive assembly; do "$py" "$v4/transfer_panel.py" --replay --out "$data/transfer/$method.retention.jsonl"; done
"$py" -m experiments.native_modality_v4.controller_replay "$data/storage" "$data/request-encoder"
"$py" -m experiments.native_modality_v4.controller_verify_adapters "$data"/storage/* --output "$v4/.runs/cpu-predictions.json"
"$py" -m experiments.native_modality_v4.encoder_metrics "$data" --output "$v4/.runs/encoder-comparison.json"
cmp "$v4/.runs/encoder-comparison.json" "$v4/results/encoder-comparison.json"
cmp "$v4/.runs/cpu-predictions.json" "$v4/results/cpu-regeneration.json"
"$py" -m unittest experiments.native_modality_v4.effects.controls
"$py" -m experiments.native_modality_v4.effects.replay --out "$data/effects" --metrics "$v4/.runs/effects.json"
cmp "$v4/.runs/effects.json" "$v4/results/effect-composition.json"
"$py" -m experiments.native_modality_v4.effects.verify_weights --out "$data/effects" --device cpu
"$py" -m experiments.native_modality_v4.effects.independent --out "$data/effects" --metrics "$v4/.runs/effect-independent.json"
cmp "$v4/.runs/effect-independent.json" "$v4/results/effect-independent.json"
"$py" -m experiments.native_modality_v4.examples "$data" --out "$v4/.runs/live-and-failure.json"
cmp "$v4/.runs/live-and-failure.json" "$v4/results/live-and-failure.json"
"$py" -m experiments.native_modality_v4.metrics "$data" --check
echo "Verified Reflex v4"
