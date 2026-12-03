#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
m=experiments.native_modality_v9
v=experiments/native_modality_v9
d=$v/.runs/evidence
py=${REFLEX_V9_PYTHON:-python3}
py=$("$py" -c 'import sys;print(sys.executable)')
mode=${1:-all}
case "$mode" in restore|demo|learning|guest|source|firmware|all) ;; *) echo 'Use restore, demo, learning, guest, source, firmware or all.' >&2; exit 2;; esac
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
outputs=${REFLEX_V9_OUTPUT:-$scratch/fresh}
mkdir -p "$outputs"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 TOKENIZERS_PARALLELISM=false
for group in native_modality_v9; do
    "$py" scripts/restore_research_artifacts.py "$group" --manifest "experiments/$group/results/artifact-manifest.json" --store "${REFLEX_V9_STORE:-$scratch/store}"
done
image=${REFLEX_V9_BOOT:-$v/.runs/release/reflex-v9.elf}
q=${REFLEX_V9_QUANT:-$v/.runs/q8}
export REFLEX_V9_QUANT="$q" REFLEX_V9_PYTHON="$py"
"$py" -S -m "$m.boot_assets" --image "$image" --quant "$q" --metadata "$d/infer"
if [[ $mode == restore ]]; then exit 0; fi
if [[ $mode == demo || $mode == guest || $mode == all ]]; then
    "$py" -S -m "$m.guest.verify" --image "$image" --out "$outputs/protection.json"
    "$py" -S -m "$m.demo" --image "$image" --out "$outputs/demo"
fi
if [[ $mode == demo ]]; then exit 0; fi
if [[ $mode == all || $mode == learning || $mode == source ]]; then
    for version in v7 v8; do
        group=native_modality_$version
        "$py" scripts/restore_research_artifacts.py "$group" --manifest "experiments/$group/results/artifact-manifest.json" --store "${REFLEX_V9_STORE:-$scratch/store}"
    done
fi
if [[ $mode != firmware ]]; then
    "$py" -m unittest -q "$m.abi.test_objects"
    "$py" -m "$m.infer.native" --export "$q" --out "$scratch/native"
    lib="$scratch/native/reflex9-lm.so"
fi
if [[ $mode == all || $mode == learning ]]; then
    "$py" -m "$m.infer.selection" --root "$d/screen" --out "$scratch/selection.json"
    cmp "$scratch/selection.json" "$d/infer/selection.json"
    "$py" -m "$m.learn.cache" unpack --kind quant --archive "$d/learn/features-quant.npz" --cache "$scratch/q"
    "$py" -m "$m.learn.cache" unpack --kind float --archive "$d/learn/features-float.npz" --cache "$scratch/f"
    "$py" -m "$m.learn.study" replay --out "$d/learn" --features "$scratch/q" --float-features "$scratch/f"
    "$py" -m "$m.learn.followup" --out "$d/learn" --features "$scratch/q" --replay
    "$py" -m "$m.learn.refit" --features "$scratch/q" --reference "$d/learn"
    "$py" -m "$m.learn.native_audit" --library "$lib" --out "$d/learn" --dest "$d/learn" --replay
    "$py" -m "$m.learn.baselines" v8 --out "$d/learn" --v7 experiments/native_modality_v7/.runs/evidence --v8 experiments/native_modality_v8/.runs/evidence --replay
    "$py" -m "$m.learn.comparison" --out "$d/learn" --replay
    "$py" -m "$m.predicates.study" replay --model "$scratch/unused" --out "$d/predicates" --cache "$d/predicates/projected-features.npz"
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 "$py" -m "$m.predicates.study" fit --model "$scratch/unused" --out "$scratch/predicate-refit" --cache "$d/predicates/projected-features.npz"
    cmp "$scratch/predicate-refit/predicate.bin" "$d/predicates/predicate.bin"
fi
if [[ $mode == guest || $mode == all ]]; then
    for variant in standalone diagnostic grammar diagnostic-grammar; do
        bash "$v/build.sh" "$scratch/$variant" "$variant"
    done
    if [[ ${REFLEX_V9_STRICT_ELF:-0} == 1 ]]; then
        cmp "$scratch/standalone/reflex-v9.elf" "$image"
        echo 'Rebuilt x86-64 Qwen ELF matches the public download byte for byte.'
    fi
    "$py" -m "$m.infer.guest_audit" --image "$scratch/standalone/reflex-v9.elf" --lib "$lib" --head "$d/learn/head.bin" --out "$outputs/parity"
    "$py" -S -m "$m.grammar_demo" --image "$scratch/grammar/reflex-v9.elf" --out "$outputs/grammar-demo"
    "$py" -m "$m.predicates.guest_eval" --image "$image" --out "$outputs/predicates"
    for pair in diagnostic:guest diagnostic-grammar:grammar; do
        label=${pair#*:}
        "$py" -m "$m.bench.guest_eval" --image "$scratch/${pair%:*}/reflex-v9.elf" --out "$outputs/$label" --jobs "${REFLEX_V9_JOBS:-3}"
        cmp "$d/$label/guest-summary.json" "$outputs/$label/guest-summary.json"
    done
    if [[ $mode == all ]]; then
        "$py" -S -m "$m.bench.timing" --image "$scratch/diagnostic/reflex-v9.elf" --v8 experiments/native_modality_v8/.runs/evidence/images/baseline.elf --out "$outputs/timing.json"
    fi
fi
if [[ $mode == firmware ]]; then
    bash "$v/build.sh" "$scratch/fw-build" firmware
    "$py" -S -m "$m.guest.firmware" --kernel "$scratch/fw-build/reflex-v9.elf" --out "$scratch/reflex.img" --loader-dir "${REFLEX_V9_LIMINE:-$scratch/limine}"
    "$py" -S -m "$m.guest.firmware_verify" --image "$scratch/reflex.img" --firmware-dir "${REFLEX_V9_OVMF:-/opt/homebrew/share/qemu}" --prompt 'Set the batch floor to 23 ms.' --out "$outputs/firmware.json"
fi
if [[ $mode == source ]]; then
    src=${REFLEX_V9_SOURCE:-$v/.runs/source}
    device=${REFLEX_V9_TORCH_DEVICE:-cpu}
    for model in smol qwen; do
        "$py" -m "$m.infer.source" "$model" "$src/$model"
        "$py" -m "$m.infer.screen" --model "$model" --source "$src/$model" --device "$device" --out "$outputs/screen-$model.json"
    done
    "$py" -m "$m.infer.screen" --model tiny --source experiments/native_modality_v8/.runs/evidence/transformer/source --out "$outputs/screen-tiny.json"
    "$py" -m "$m.infer.selection" --root "$outputs" --out "$outputs/source-selection.json"
    "$py" -m "$m.infer.export" --source "$src/qwen" --out "$scratch/requant"
    cmp "$q/weights.bin" "$scratch/requant/weights.bin"
    cmp "$q/vocab.bin" "$scratch/requant/vocab.bin"
    "$py" -m "$m.infer.token_audit" --source "$src/qwen" --lib "$lib" --out "$outputs/tokenization.json"
    "$py" -m "$m.infer.audit" --source "$src/qwen" --lib "$lib" --device "$device" --out "$outputs/source-fidelity"
    "$py" -m "$m.infer.quant_screen" --source "$src/qwen" --lib "$lib" --original "$outputs/screen-qwen.json" --out "$outputs/quant-screen.json"
    "$py" -m "$m.learn.baselines" text --source "$src/qwen" --device "$device" --out "$d/learn" --replay
    "$py" -m "$m.predicates.diagnosis" --model "$src/qwen" --out "$d/predicates" --cache "$d/predicates/projected-features.npz" --replay
fi
"$py" -m "$m.metrics" --data "$d" --out "$v/results/metrics.json" --check
echo "Verified Reflex v9 ($mode)."
