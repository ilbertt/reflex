#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
m=experiments.native_modality_v8
v=experiments/native_modality_v8
d=$v/.runs/evidence
v7=experiments/native_modality_v7/.runs/evidence
py=${REFLEX_V8_PYTHON:-python3}
py=$("$py" -c 'import sys;print(sys.executable)')
mode=${1:-all}
case "$mode" in restore|demo|guest|learning|transformer|performance|refit|all) ;; *) echo "Use restore, demo, guest, learning, transformer, performance, refit or all." >&2; exit 2;; esac
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
for version in v7 v8; do
    group=native_modality_$version
    "$py" scripts/restore_research_artifacts.py "$group" --manifest "experiments/$group/results/artifact-manifest.json" --store "${REFLEX_V8_STORE:-$scratch/store}"
done
if [[ $mode == restore ]]; then exit 0; fi
if [[ $mode == demo || $mode == guest || $mode == all ]]; then
    "$py" -S -m "$m.demo" --image "$d/images/baseline.elf" --out "$scratch/demo"
    "$py" -S -m "$m.machine.verify" --image "$d/images/baseline.elf" --out "$scratch/protection.json"
fi
if [[ $mode == learning || $mode == all ]]; then
    "$py" -m "$m.intent.check_quantities"
    "$py" -m "$m.intent.study" replay --v7 "$v7" --out "$d/intent"
    "$py" -m "$m.intent.crossover" --v7 "$v7" --out "$d/intent" --replay
    "$py" -m "$m.intent.guest_panel" --v7 "$v7" --out "$d/intent" --replay
    "$py" -m "$m.neural.audit" --v7 "$v7" --out "$scratch/port"
fi
if [[ $mode == guest || $mode == all ]]; then
    REFLEX_V8_PYTHON="$py" bash "$v/build_images.sh" "$scratch/build" "$d"
    if [[ ${REFLEX_V8_STRICT_ELF:-0} == 1 ]]; then
        for pair in base:baseline normalized:normalized improved:improved transformer:transformer; do
            cmp "$scratch/build/${pair%:*}/reflex-v8.elf" "$d/images/${pair#*:}.elf"
        done
        echo "Four rebuilt ELFs matched the release byte for byte."
    fi
    "$py" -S -m "$m.demo" --image "$scratch/build/base/reflex-v8.elf" --out "$scratch/rebuilt-demo"
    "$py" -m "$m.neural.guest_audit" --v7 "$v7" --intent "$d/intent" --baseline-image "$scratch/build/base/reflex-v8.elf" --improved-image "$scratch/build/improved/reflex-v8.elf" --out "$scratch/parity"
    "$py" -m "$m.field_trials" --images "$d/images" --data "$d" --out "$scratch/live"
    "$py" - "$scratch/live/live-language.json" "$d/live/live-language.json" <<'PY'
import json,sys
new,old=[json.load(open(p)) for p in sys.argv[1:]]
assert [(r["arm"],r["id"],r["packets"],r["exact"],r["action"]) for r in new] == [(r["arm"],r["id"],r["packets"],r["exact"],r["action"]) for r in old]
PY
fi
if [[ $mode == transformer || $mode == all ]]; then
    "$py" -m "$m.transformer.verify" --image "$d/images/transformer.elf" --source "$d/transformer/source" --data "$d/transformer" --out "$scratch/transformer"
    "$py" -S -m "$m.transformer.demo" --image "$d/images/transformer.elf" --out "$scratch/transformer"
fi
if [[ $mode == performance || $mode == all ]]; then
    "$py" -m "$m.performance" --image "$d/images/baseline.elf" --v7 "$v7" --out "${REFLEX_V8_TIMINGS:-$scratch/performance}"
    "$py" -m "$m.neural.export" --v7 "$v7" --out "$scratch/compiler-params"
    "$py" -m "$m.machine.build" --weights "$scratch/compiler-params" --measure-compiler --out-dir "$scratch/compiler"
    "$py" -S -m "$m.compiler_timing" --image "$scratch/compiler/reflex-v8.elf" --out "$scratch/commit-timing.json"
fi
if [[ $mode == refit || $mode == all ]]; then
    "$py" -m "$m.refit" --v7 "$v7" --reference "$d/intent" --out "$scratch/refit"
    mkdir -p "$scratch/head"
    cp "$d/transformer/head.safetensors" "$scratch/head/"
    # The transformer reference fit used single-threaded BLAS.
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 "$py" -m "$m.transformer.export" --source "$d/transformer/source" --out "$scratch/transform-build" --evidence "$scratch/head" --refit
fi
"$py" -m "$m.metrics" --data "$d" --out "$v/results/metrics.json" --check
echo "Verified Reflex v8 ($mode)."
