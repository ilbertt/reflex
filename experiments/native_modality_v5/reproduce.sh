#!/usr/bin/env bash
# Verify trained exports and raw action/receipt archives on CPU.
set -euo pipefail
cd "$(dirname "$0")/../.."
v=experiments/native_modality_v5
previous=experiments/native_modality_v4
py=${REFLEX_V5_PYTHON:-python3}
py=$("$py" -c 'import sys;print(sys.executable)')
module=experiments.native_modality_v5
data="$v/.runs/evidence"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
restore() {
  "$py" scripts/restore_research_artifacts.py "$1" --manifest "$2/results/artifact-manifest.json" --store "${REFLEX_V5_STORE:-$tmp/empty-store}"
}
restore native_modality_v4 "$previous"
restore native_modality_v5 "$v"
"$py" -m pytest -q "$v"
"$py" -m "$module.diagnose" --v4 "$previous/.runs/evidence" --out "$tmp/diag"
for f in broad.jsonl effects.jsonl summary.json; do cmp "$tmp/diag/$f" "$data/diagnostics/$f"; done
"$py" -m "$module.suite_audit" --out "$tmp/receipt.json" --records "$tmp/teachers.json.gz" >/dev/null
cmp "$tmp/receipt.json" "$v/suite-receipt.json"
cmp "$tmp/teachers.json.gz" "$data/corpus/teachers.json.gz"
"$py" -m "$module.model_replay" "$data"/models/* --out "$tmp/policy-replay.json"
"$py" -m "$module.model_replay" "$data"/models/* --neural --out "$tmp/policy-neural.json"
"$py" -m "$module.model_diagnose" "$data"/models/* --out "$tmp/policy-bindings.json"
"$py" -m "$module.input_ablation" --model "$data/models/typed-42" --out "$data/input-ablation" --check
"$py" -m "$module.literal_queries" --models "$data/models" --out "$data/literal" --replay --metrics "$tmp/literal.json"
"$py" -m "$module.stress" --models "$data/models" --out "$tmp/stress.json"
"$py" -m "$module.graph_study" --out "$data/graph" --replay --device cpu
"$py" -m "$module.relational_verify" "$data/relational" --out "$tmp/relational-regression.json"
"$py" -m "$module.interventions" "$data" --out "$tmp/body-registration.json"
"$py" -m "$module.discriminate" "$data" --out "$tmp/cross-boundary.json"
"$py" -m "$module.path_audit" "$data" --out "$tmp/numeric-boundary.json"
"$py" -m "$module.paired_live" "$data" --out "$data/paired" --device cpu --replay --metrics "$tmp/paired-live.json"
for f in policy-replay policy-neural policy-bindings literal stress relational-regression body-registration cross-boundary numeric-boundary paired-live; do cmp "$tmp/$f.json" "$v/results/$f.json"; done
"$py" -m "$module.subgraph.study" --out "$data/subgraph" --replay --metrics "$tmp/subgraph.json"
cmp "$tmp/subgraph.json" "$v/results/subgraph.json"
"$py" -m "$module.subgraph.ownership" --out "$data/subgraph" --metrics "$tmp/subgraph-ownership.json"
cmp "$tmp/subgraph-ownership.json" "$v/results/subgraph-ownership.json"
"$py" -m "$module.examples" "$data" --out "$tmp/representative.json"
cmp "$tmp/representative.json" "$v/results/representative.json"
"$py" -m "$module.metrics" "$data" --check
echo "Verified Reflex v5"
