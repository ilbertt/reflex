#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
m=experiments.native_modality_v6
v=experiments/native_modality_v6
v5=experiments/native_modality_v5/.runs/evidence
data=$v/.runs/evidence
py=${REFLEX_V6_PYTHON:-python3}
py=$("$py" -c 'import sys;print(sys.executable)')
engine=${REFLEX_V6_NATIVE_PYTHON:-$py}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for ver in v5 v6; do
  group=native_modality_$ver
  "$py" scripts/restore_research_artifacts.py "$group" --manifest "experiments/$group/results/artifact-manifest.json" --store "${REFLEX_V6_STORE:-$tmp/empty}"
done
"$py" -m pytest -q "$v"
"$engine" -m unittest -q "$m.test_native"
"$py" -m "$m.binding.corpus" --v5 "$v5" --out "$tmp/event-training.json.gz" --receipt "$tmp/events.json"
cmp "$tmp/event-training.json.gz" "$data/corpus/event-training.json.gz"
cmp "$tmp/events.json" "$v/binding/corpus-receipt.json"
"$py" -m "$m.binding.legacy" --v5 "$v5" --out "$data/binding-legacy" --check
"$py" -m "$m.binding.replay" --out "$data/binding" --v5 "$v5" --metrics "$tmp/binding-replay.json" --strict
"$py" -m "$m.binding.analysis" --out "$data/binding" --v5 "$v5" --metrics "$tmp/binding-field-analysis.json"
"$py" -m "$m.binding.exact" --out "$data/exact-binding" --replay --device cpu
"$py" -m "$m.binding.guard_probe" --out "$data/exact-binding" --metrics "$tmp/binding-guard-probe.json"
"$py" -m "$m.binding.ground" --out "$data/grounding" --v5 "$v5" --device cpu --replay --metrics "$tmp/binding-grounding.json"
"$py" -m "$m.scheduler" replay --device cpu --out "$data/scheduler"
"$py" -m "$m.schedule_verify" --models "$data/scheduler" --corpus "$tmp/scheduling.json.gz" --out "$tmp/scheduler-audit.json"
cmp "$tmp/scheduling.json.gz" "$data/corpus/scheduling.json.gz"
for host in linux mac; do
  "$py" -m "$m.worker_verify" --check "$data/worker/$host.json"
  "$py" -m "$m.pool_audit" "$data/pool/$host" --out "$tmp/$host-audit.json"
  "$py" -m "$m.pool_secondary" --out "$data/pool/$host-panel" --replay --metrics "$tmp/$host-panel.json"
  "$py" -m "$m.pool_crossover" --out "$data/pool/$host-crossover" --v5-evidence "$v5" --replay --metrics "$tmp/$host-crossover.json"
done
"$py" -m "$m.pool_measurements" "$data/pool" --out "$tmp/pool-comparison.json"
"$py" -m "$m.native_verify" "$data" --out "$tmp/native-cpu.json"
"$py" -m "$m.path_audit" --scheduler "$data/scheduler" --v5 "$v5" --out "$tmp/numerical-path.json"
for f in binding-replay binding-field-analysis binding-guard-probe binding-grounding scheduler-audit linux-audit mac-audit linux-panel mac-panel linux-crossover mac-crossover pool-comparison native-cpu numerical-path; do
  cmp "$tmp/$f.json" "$v/results/$f.json"
done
# Time-varying actual CPU/memory is independently checked rather than compared byte for byte.
"$py" -m "$m.worker_verify" --out "$tmp/fresh-worker.json"
"$py" -m "$m.native_demo" --scheduler "$data/scheduler" --engine-python "$engine" --out "$tmp/fresh-native.json"
"$py" -m "$m.demo" --adapter "$data/scheduler/typed-42/adapter.safetensors" --v5 "$v5" --scenario change --canonical --out "$tmp/fresh-live.json"
"$py" -c 'import json,sys; v=json.load(open(sys.argv[1]))["verdict"]; assert v["jobs"]==v["correct_outputs"] and v["initial_policy"] and v["revised_policy"] and v["pending_at_change"]>0 and v["preserved"] and v["invalid_edit_rejected"]' "$tmp/fresh-live.json"
"$py" -m "$m.illustration" "$data" --v5 "$v5" --out "$tmp/held-change.json"
cmp "$tmp/held-change.json" "$v/results/held-change.json"
"$py" -m "$m.metrics" "$data" --check
echo "Verified Reflex v6"
