#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
m=experiments.native_modality_v10
v=experiments/native_modality_v10
d=$v/.runs/evidence
l=$d/learn
mode=${1:-all}
case "$mode" in restore|demo|learning|guest|profile|source|firmware|all) ;; *) echo "Use restore, demo, learning, guest, profile, source, firmware or all." >&2; exit 2;; esac
py=${REFLEX_V10_PYTHON:-python3}
py=$("$py" -c 'import sys;print(sys.executable)')
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
out=${REFLEX_V10_OUTPUT:-$scratch/fresh}
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false REFLEX_V10_PYTHON="$py"
store=${REFLEX_V10_STORE:-$scratch/empty-store}
restore() {
    "$py" scripts/restore_research_artifacts.py "$1" --manifest "experiments/$1/results/artifact-manifest.json" --store "$store"
}
restore native_modality_v10
image=${REFLEX_V10_BOOT:-$v/.runs/release/reflex-v10.elf}
quant=${REFLEX_V10_QUANT:-$v/.runs/q8}
export REFLEX_V10_QUANT="$quant" REFLEX_V9_QUANT="$quant"
"$py" -S -m "$m.assets" --image "$image" --quant "$quant" --data "$d"
if [[ $mode == restore ]]; then exit 0; fi
if [[ $mode == demo || $mode == guest || $mode == all ]]; then
    "$py" -S -m "$m.machine.verify" --image "$image" --out "$out/protection.json"
    env -i PATH="$PATH" LANG=C "$py" -S -m "$m.demo" --image "$image" --out "$out/disconnected"
fi
if [[ $mode == demo ]]; then exit 0; fi
if [[ $mode == learning || $mode == all ]]; then
    "$py" -m "$m.learn.study" replay --out "$l" --support "$l/support-features.npz" --held "$l/held.json" --held-features "$l/held-features.npz"
    "$py" -m "$m.learn.secondary" replay --out "$l" --support "$l/support-features.npz" --held "$l/held.json" --held-features "$l/held-features.npz" --extra-features "$l/secondary-features.npz"
    "$py" -m "$m.learn.native_audit" --root "$l" --held "$l/held.json" --out "$out/native-audit.json"
    "$py" -m "$m.learn.beam_audit" --root "$l" --out "$out/beam-audit.json"
    "$py" -m "$m.learn.diagnostics" --root "$l" --check
    "$py" -m "$m.learn.link" replay --out "$l/link" --features "$l/link/features.npz" --requests "$v/bench/linked.txt"
    "$py" -m "$m.learn.link_audit" --root "$l" --check
    "$py" -m "$m.router.study" --data "$l" --out "$d/router" --check
    "$py" -m "$m.recall.study" --root "$l" --out "$d/recall" --replay
    "$py" -m "$m.recall.audit" --root "$l" --recall "$d/recall" --compact "$d/compact"
    "$py" -m "$m.perf.verify" --records "$d/perf" --linux "$d/linux"
fi
if [[ $mode == guest || $mode == all ]]; then
    bash "$v/build.sh" "$scratch/build"
    rebuilt=$scratch/build/reflex-v10.elf
    if [[ ${REFLEX_V10_STRICT_ELF:-0} == 1 ]]; then
        cmp "$image" "$rebuilt"
        echo 'Rebuilt v10 workspace ELF matched every public byte.'
    fi
    bash "$v/build.sh" "$scratch/fixture" fixture
    fixture=$scratch/fixture/reflex-v10-mechanism.elf
    "$py" -S -m "$m.machine.verify" --fixture --image "$fixture" --out "$out/fixture.json"
    "$py" -S -m "$m.machine.property" --image "$fixture" --out "$out/property.json"
    "$py" -m "$m.bench.feedback" --image "$rebuilt" --out "$out/examples"
    "$py" -S -m "$m.bench.check" --data "$d" --fresh "$out/examples" --examples
    jobs=${REFLEX_V10_JOBS:-3}
    "$py" -m "$m.bench.guest" --image "$rebuilt" --jobs "$jobs" --out "$out/panel"
    "$py" -S -m "$m.bench.check" --data "$d" --fresh "$out/panel"
    "$py" -S -m "$m.learn.link_guest" --image "$rebuilt" --data "$l/link" --out "$out/link" --jobs "$jobs"
    "$py" -m "$m.recall.guest" --image "$rebuilt" --recall "$d/recall" --out "$out/recall" --jobs "$jobs"
    "$py" -S -m "$m.machine.routine" --image "$rebuilt" --fixture "$fixture" --out "$out/routine"
fi
if [[ $mode == source || $mode == profile || $mode == all ]]; then
    restore native_modality_v9
    export REFLEX_V9_DATA=experiments/native_modality_v9/.runs/evidence REFLEX_V10_LINUX="$d/linux"
fi
if [[ $mode == profile || $mode == all ]]; then
    bash "$v/perf/reproduce.sh" "$out/profile"
fi
if [[ $mode == source ]]; then
    restore native_modality_v7
    base=experiments/native_modality_v7/.runs/evidence/learning/typed-42
    source_dir=${REFLEX_V10_SOURCE:-$v/.runs/source/qwen}
    "$py" -m experiments.native_modality_v9.infer.source qwen "$source_dir"
    "$py" -m experiments.native_modality_v9.infer.native --export "$quant" --out "$scratch/native"
    lib=$scratch/native/reflex9-lm.so
    "$py" -m "$m.learn.features" --lib "$lib" --base "$base" --out "$l/support-features.npz" --verify-existing
    for pair in held:held-features secondary-panel:secondary-features; do
        "$py" -m "$m.learn.features" --lib "$lib" --base "$base" --extra "$l/${pair%:*}.json" --out "$l/${pair#*:}.npz" --verify-existing
    done
    "$py" -m "$m.learn.features" --lib "$lib" --base "$base" --extra "$l/link/input.json.gz" --out "$l/link/features.npz" --verify-existing
    "$py" -m "$m.learn.text_baseline" --source "$source_dir" --held "$l/held.json" --out "$l/text.json.gz" --device "${REFLEX_V10_TORCH_DEVICE:-cpu}" --verify
fi
if [[ $mode == firmware ]]; then
    bash "$v/build.sh" "$scratch/fw" firmware
    "$py" -S -m "$m.machine.firmware" --kernel "$scratch/fw/reflex-v10.elf" --out "$scratch/reflex.img" --loader-dir "${REFLEX_V10_LIMINE:-$scratch/limine}"
    "$py" -S -m "$m.machine.firmware_verify" --image "$scratch/reflex.img" --firmware-dir "${REFLEX_V10_OVMF:-/opt/homebrew/share/qemu}" \
        --prompt 'Add x and y.' --x 6 --y 9 --expected 15 --out "$out/firmware.json"
fi
"$py" -m "$m.metrics" --data "$d" --out "$v/results/metrics.json" --check
echo "Verified Reflex v10 ($mode)."
