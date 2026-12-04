#!/usr/bin/env bash
# Full public replay. Keep the immutable release evidence separate from fresh receipts.
set -euo pipefail
cd "$(dirname "$0")/../.."
m=experiments.native_modality_v11
v=experiments/native_modality_v11
v10=experiments/native_modality_v10
mode=${1:-all}
case "$mode" in restore|host|guest|firmware|source|trials|all) ;; *) echo "Use restore, host, guest, firmware, source, trials or all." >&2; exit 2;; esac
py=${REFLEX_V11_PYTHON:-python3}
py=$("$py" -c 'import sys;print(sys.executable)')
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
out=${REFLEX_V11_OUTPUT:-$scratch/fresh}
mkdir -p "$out"
out=$(cd "$out" && pwd)
d="$PWD/$v/.runs/evidence"
s="$d/study"
d10="$PWD/$v10/.runs/evidence"
q8=${REFLEX_V10_QUANT:-"$PWD/$v10/.runs/q8"}
release="$PWD/$v/.runs/release"
case "$out/" in "$d/"*|"$release/"*) echo 'Choose an output directory outside the release evidence and assets.' >&2; exit 2;; esac
store=${REFLEX_V11_STORE:-$scratch/empty-store}
export REFLEX_V10_PYTHON="$py" REFLEX_V11_PYTHON="$py" REFLEX_V10_STORE="$store"
export REFLEX_V11_DATA="$d10" REFLEX_V11_QUANT="$q8"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false

if [[ $(uname -s) == Darwin ]] && command -v brew >/dev/null; then
    brewroot=$(brew --prefix)
    export PATH="$brewroot/opt/llvm/bin:$brewroot/opt/lld/bin:$PATH"
fi
ovmf=${REFLEX_V11_OVMF:-${brewroot:-/usr}/share/qemu}
restore() {
    "$py" scripts/restore_research_artifacts.py "$1" --manifest "experiments/$1/results/artifact-manifest.json" --store "$store"
}
mod() { "$py" -m "$m.$1" "${@:2}"; }
same() { "$py" -S -m "$m.replay" "$1" "$2"; }
# The sealed driver receives only a fixed human input script, a serial console and
# the published model-containing image. It runs with Python site packages disabled.
sealed() {
    env -i PATH="$PATH" LANG=C QEMU="${QEMU:-qemu-system-x86_64}" "$py" -S -m "$m.machine.sealed" "$@"
}
restore native_modality_v11
bash "$v10/reproduce.sh" restore
"$py" -S -m "$m.assets" --dest "$release"
if [[ $mode == restore ]]; then exit 0; fi

if [[ $mode == source ]]; then
    restore native_modality_v7
    source_dir=${REFLEX_V11_SOURCE:-"$v/.runs/source/qwen"}
    "$py" -m experiments.native_modality_v9.infer.source qwen "$source_dir"
    "$py" -m experiments.native_modality_v9.infer.native --export "$q8" --out "$scratch/native"
    mod study.features --lib "$scratch/native/reflex9-lm.so" --base experiments/native_modality_v7/.runs/evidence/learning/typed-42 --out "$s/features.npz" --replay
    mod study.text --source "$source_dir" --out "$s/text.json.gz" --device "${REFLEX_V11_TORCH_DEVICE:-mps}" --replay
fi
if [[ $mode == host || $mode == source || $mode == all ]]; then
    mod bench.splits --v10 "$d10" --out "$out/splits.json"
    same "$s/splits.json" "$out/splits.json"
    mod gen.diagnose --v10 "$d10" --out "$d/gen" --check
    mod gen.audit --v10 "$d10" --out "$d/gen" --check
    mod gen.search_audit --out "$d/gen" --check
    mod study.experiment --v10 "$d10" --features "$s/features.npz" --text "$s/text.json.gz" --out "$s" --replay
    mod study.diagnostics --out "$s" --replay
fi

if [[ $mode == guest || $mode == trials || $mode == all ]]; then
    direct="$release/reflex-v11.elf"
    jobs=${REFLEX_V11_JOBS:-2}
    case "$jobs" in 1|2|3) ;; *) echo 'REFLEX_V11_JOBS accepts 1, 2 or 3.' >&2; exit 2;; esac
    shard() {
        local module=$1 folder=$2 which pid failed=0
        shift 2
        local pids=()
        for ((which=0; which<jobs; which++)); do
            mod "$module" --image "$direct" --out "$folder" --start "$which" --step "$jobs" "$@" &
            pids+=("$!")
        done
        for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
        return "$failed"
    }
fi
if [[ $mode == trials ]]; then
    shard study.trials "$out/trials"
    mod replay "$d/trials" "$out/trials" --trials
fi
if [[ $mode == guest || $mode == all ]]; then
    bash "$v/build.sh" "$scratch/direct" standalone
    direct="$scratch/direct/reflex-v11.elf"
    cmp "$release/reflex-v11.elf" "$direct"
    bash "$v/build.sh" "$scratch/fixture" fixture
    mod machine.verify --image "$scratch/fixture/reflex-v11-mechanism.elf" --fixture --out "$out/fixture.json"
    mod machine.verify --image "$direct" --out "$out/protection.json"
    same "$d/machine/fixture.json" "$out/fixture.json"
    same "$d/machine/protection.json" "$out/protection.json"
    mod machine.latency --image "$direct" --out "$out/latency.json"
    sealed --image "$direct" --out "$out/sealed-direct.json"
    same "$d/machine/sealed-direct.json" "$out/sealed-direct.json"
    sealed --image "$direct" --script "$v/machine/review.json" --out "$out/sealed-review.json"
    same "$d/machine/sealed-review.json" "$out/sealed-review.json"
    sealed --image "$direct" --script "$v/machine/structural.json" --out "$out/sealed-structural.json"
    same "$d/machine/sealed-structural.json" "$out/sealed-structural.json"
    mod machine.audit --kernel64 "$scratch/direct/kernel64.elf" --transcript "$out/sealed-direct.json" --out "$out/numerical-path.json"
    same "$d/machine/numerical-path.json" "$out/numerical-path.json"
    mod machine.record --transcript "$out/sealed-direct.json" --out "$out/standalone.cast"
    for pref in difference product; do
        mod machine.personalize --image "$direct" --preference "$pref" --out "$out/personalization-$pref.json"
        same "$d/machine/personalization-$pref.json" "$out/personalization-$pref.json"
    done
    mkdir -p "$out/study"
    cp "$s/comparisons.json.gz" "$out/study/comparisons.json.gz"
    shard study.guest "$out/study/guest" --host "$s/comparisons.json.gz"
    same "$s/guest" "$out/study/guest"
    mod study.preference --image "$direct" --out "$out/study"
    same "$s/guest-preferences.json.gz" "$out/study/guest-preferences.json.gz"
    mod study.guest_report --out "$out/study" --split "$s/splits.json"
    same "$s/guest-summary.json" "$out/study/guest-summary.json"
    same "$s/structural-summary.json" "$out/study/structural-summary.json"
    mod study.checkpoint --image "$direct" --out "$s" --checkpoint "$scratch/workspace.mig" --replay
    shard study.challenge "$out/challenge" --internal
    mod replay "$d/challenge" "$out/challenge" --challenge
fi
if [[ $mode == firmware || $mode == all ]]; then
    bash "$v/build.sh" "$scratch/firmware" firmware
    zstd -dq "$release/reflex-v11-uefi.img.zst" -o "$scratch/public.img"
    limine=${REFLEX_V11_LIMINE:-$scratch/limine}
    mod machine.firmware --kernel "$scratch/firmware/reflex-v11.elf" --loader-dir "$limine" --out "$scratch/rebuilt.img"
    cmp "$scratch/public.img" "$scratch/rebuilt.img"
    "$py" -S -m experiments.native_modality_v10.machine.image_info --image "$release/reflex-v11.elf" --firmware-image "$scratch/firmware/reflex-v11.elf" --out "$out/layouts.json"
    same "$d/machine/layouts.json" "$out/layouts.json"
    sealed --image "$scratch/rebuilt.img" --firmware-dir "$ovmf" --out "$out/sealed-firmware.json"
    same "$d/machine/sealed-firmware.json" "$out/sealed-firmware.json"
    mod machine.ram --image "$release/reflex-v11.elf" --medium "$scratch/rebuilt.img" --firmware-dir "$ovmf" --out "$out/ram.json"
    mod replay "$d/machine/ram.json" "$out/ram.json" --ram
fi
mod metrics --data "$d" --out "$v/results/metrics.json" --check
echo "Reflex v11 $mode replay passed."
