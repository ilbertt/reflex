#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
m=experiments.native_modality_v7
v=experiments/native_modality_v7
data=$v/.runs/evidence
models=experiments/native_modality_v6/.runs/evidence/scheduler
py=${REFLEX_V7_PYTHON:-python3}
py=$("$py" -c 'import sys; print(sys.executable)')
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
mode=${1:-all}
case "$mode" in all|host|guest|refit|restore) ;; *) echo "Use all, host, guest, refit or restore" >&2; exit 2;; esac
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
for version in v6 v7; do
    group=native_modality_$version
    "$py" scripts/restore_research_artifacts.py "$group" --manifest "experiments/$group/results/artifact-manifest.json" --store "${REFLEX_V7_STORE:-$scratch/store}"
done
if [[ $mode == restore ]]; then exit 0; fi
if [[ $mode == refit ]]; then
    "$py" -m "$m.refit" --out "$scratch/refit" --base "$models/typed-42" --models "$data/learning"
    exit 0
fi
if [[ $mode == all || $mode == host ]]; then
    "$py" -m unittest -q "$m.lifecycle.test_lifecycle"
    "$py" -m "$m.diagnose" --models "$models" --summary "$scratch/diagnosis.json" --records "$scratch/diagnosis-records.json"
    cmp "$scratch/diagnosis.json" "$v/results/v6-diagnosis.json"
    cmp "$scratch/diagnosis-records.json" "$data/v6-diagnosis.json"
    "$py" -m "$m.legacy" --models "$models" --out "$scratch/legacy.json"
    cmp "$scratch/legacy.json" "$v/results/legacy.json"
    "$py" -m "$m.learning.study" teacher --out "$data/learning"
    "$py" -m "$m.learning.study" replay --out "$data/learning"
    "$py" -m "$m.learning.temporal" replay --out "$data/learning"
    "$py" -m "$m.learning.shape" replay --out "$data/learning"
    "$py" -m "$m.learning.check_path" --out "$data/learning"
    "$py" -m "$m.transfer" --models "$data/learning" --out "$scratch/feedback.json.gz" --summary "$scratch/feedback.json"
    cmp "$scratch/feedback.json" "$v/results/feedback.json"
    "$py" -c 'import gzip,sys; assert gzip.decompress(open(sys.argv[1],"rb").read())==gzip.decompress(open(sys.argv[2],"rb").read())' "$scratch/feedback.json.gz" "$data/feedback.json.gz"
    for folder in host/bench-canonical host/bench-independent host-pilot/bench host-pilot/bench-independent; do
        "$py" -m "$m.lifecycle.benchmark" --replay --legacy "$scratch/legacy.json" --output "$data/$folder"
    done
    for wording in canonical independent; do
        "$py" -m "$m.lifecycle.demo" --policies "$data/learning/pair-$wording.json" --adapter "$data/learning/typed-42" --output "$scratch/demo-$wording"
    done
    "$py" -m "$m.lifecycle.probe" --policies "$data/learning/pair-canonical.json" --adapter "$data/learning/typed-42" --output "$scratch/probe"
    "$py" -S -m "$m.lifecycle.cold" --save-pair "$data/learning/pair-canonical.json" --image "$scratch/policy.bin"
    cmp "$scratch/policy.bin" "$data/host/policy.bin"
    "$py" -S -m "$m.lifecycle.cold" --image "$scratch/policy.bin"
    "$py" -m "$m.check_live" "$scratch"
fi
if [[ $mode == all || $mode == guest ]]; then
    "$py" -m "$m.guest.verify" --out-dir "$scratch/boot" --output "$scratch/rebuilt.json"
    image=$data/guest/reflex-v7.elf
    "$py" -m "$m.guest.verify" --out-dir "$scratch/restored" --image "$image" --output "$scratch/restored.json"
    "$py" -m "$m.remote" --models "$models" --image "$image" --all --summary "$scratch/remote.json"
    cmp "$scratch/remote.json" "$v/results/remote.json"
    "$py" -m "$m.guest_lifecycle" --models "$data/learning" --image "$image" --all --summary "$scratch/guest-lifecycle.json"
    cmp "$scratch/guest-lifecycle.json" "$v/results/guest-lifecycle.json"
    "$py" -m "$m.edits.study" replay --models "$data/learning" --out "$data/edits" --image "$image"
    "$py" -m "$m.short_change" --data "$data" --image "$image" --out "$scratch/short-change.json"
    cmp "$scratch/short-change.json" "$data/short-change.json"
    "$py" -m "$m.deadline" --models "$data/learning" --image "$image" --out "$scratch/five.json"
    "$py" -c 'import json,sys; new,old=[json.load(open(p)) for p in sys.argv[1:]]; assert all([r["semantic_exact"],r["requested_5000"],r["released_at_5000"]]==[old[k]["semantic_exact"],old[k]["requested_5000"],old[k]["released_at_5000"]] for k,r in new.items())' "$scratch/five.json" "$data/five-seconds.json"
fi
if [[ $mode == all ]]; then
    "$py" -m "$m.metrics" --data "$data" --out "$v/results/metrics.json" --check
fi
echo "Verified Reflex v7 ($mode)."
