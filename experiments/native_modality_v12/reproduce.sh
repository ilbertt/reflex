#!/usr/bin/env bash
# Restore immutable publication inputs, then write fresh receipts to a separate directory.
set -euo pipefail
cd "$(dirname "$0")/../.."
m=experiments.native_modality_v12
v=experiments/native_modality_v12
v10=experiments/native_modality_v10
v11=experiments/native_modality_v11
mode=${1:-all}
case "$mode" in restore|host|source|guest|firmware|all) ;; *) echo 'Use restore, host, source, guest, firmware or all.' >&2; exit 2;; esac
py=${REFLEX_V12_PYTHON:-python3}
py=$("$py" -c 'import sys;print(sys.executable)')
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
out=${REFLEX_V12_OUTPUT:-$scratch/fresh}
mkdir -p "$out"; out=$(cd "$out" && pwd -P)
d="$PWD/$v/.runs/evidence"
s="$d/study"
e10="$PWD/$v10/.runs/evidence"
e11="$PWD/$v11/.runs/evidence"
release="$PWD/$v/.runs/release"
old_release="$PWD/$v11/.runs/release"
case "$out/" in "$d/"*|"$release/"*) echo 'Choose an output path separate from release evidence and assets.' >&2; exit 2;; esac
jobs=${REFLEX_V12_JOBS:-2}
case "$jobs" in 1|2|3) ;; *) echo 'REFLEX_V12_JOBS accepts 1, 2 or 3.' >&2; exit 2;; esac
store=${REFLEX_V12_STORE:-$scratch/empty-store}
export REFLEX_V10_STORE="$store" REFLEX_V10_PYTHON="$py" REFLEX_V11_PYTHON="$py" REFLEX_V12_PYTHON="$py"
export REFLEX_V11_DATA="$e10" REFLEX_V11_QUANT="${REFLEX_V10_QUANT:-$PWD/$v10/.runs/q8}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false
if [[ $(uname -s) == Darwin ]] && command -v brew >/dev/null; then
    brewroot=$(brew --prefix)
    export PATH="$brewroot/opt/llvm/bin:$brewroot/opt/lld/bin:$PATH"
fi
ovmf=${REFLEX_V12_OVMF:-${brewroot:-/usr}/share/qemu}
restore() {
    "$py" scripts/restore_research_artifacts.py "$1" --manifest "experiments/$1/results/artifact-manifest.json" --store "$store"
}
mod() { local name=$1; shift; "$py" -m "$m.$name" "$@"; }
same() { mod replay compare "$1" "$2"; }
sealed() {
    env -i PATH="$PATH" LANG=C QEMU="${QEMU:-qemu-system-x86_64}" "$py" -S -m "$m.machine.sealed" "$@"
}
restore native_modality_v12
restore native_modality_v11
restore native_modality_v10
"$py" -S -m experiments.native_modality_v11.assets --dest "$old_release" --only reflex-v11.elf
"$py" -S -m "$m.assets" --dest "$release" --quant "$REFLEX_V11_QUANT" --layout "$e10/infer/layout.json"
if [[ $mode == restore ]]; then exit 0; fi
if [[ $mode == source ]]; then
    src=${REFLEX_V12_SOURCE:-"$v/.runs/source/qwen"}
    "$py" -m experiments.native_modality_v9.infer.source qwen "$src"
    mod study.textual --source "$src" --out "$s/text.json.gz" --device "${REFLEX_V12_TORCH_DEVICE:-mps}" --replay
fi
if [[ $mode == host || $mode == source || $mode == all ]]; then
    mod discovery.regression --out "$d/discovery/discovery-checks.json" --check
    mod discovery.historical --v11-gen "$e11/gen" --out "$d/discovery" --check
    mod replay freeze "$v/study"
    mod study.splits --v10 "$e10" --v11 "$e11" --out "$s/splits.json" --replay
    mod replay textual "$s/text.json.gz"
    mod verification.outcomes --records "$s" --out "$d/verification/full-outcomes.json.gz" --check
    mod verification.controls
    mod verification.archive --v10 "$e10" --v11 "$e11" --out "$d/verification/archive.json" --check
    mod verification.witnesses --records "$s" --out "$d/verification" --check
fi
# All study analyses write to the fresh folder, even when source candidate traces are reused.
if [[ $mode == host || $mode == source || $mode == all || $mode == guest ]]; then
    mkdir -p "$out/study"
    cp "$s/text.json.gz" "$s/text-timing.json" "$s/splits.json" "$out/study/"
fi
if [[ $mode == host || $mode == source ]]; then
    for policy in 0 1 2 3 4 5 6; do cp -R "$s/$policy" "$out/study/"; done
    mod study.analysis --out "$out/study" --modes 0,1,2,3,4,5,6 --compare "$s"
fi
if [[ $mode == guest || $mode == all ]]; then
    bash "$v/build.sh" "$scratch/direct" standalone
    direct="$scratch/direct/reflex-v12.elf"
    cmp "$direct" "$release/reflex-v12.elf"
    bash "$v/build.sh" "$scratch/fixture" fixture
    mod machine.verify --image "$scratch/fixture/reflex-v12-mechanism.elf" --fixture --out "$out/fixture.json"
    mod machine.verify --image "$direct" --out "$out/protection.json"
    same "$d/machine/fixture.json" "$out/fixture.json"
    same "$d/machine/protection.json" "$out/protection.json"
    for sequence in notebook composition new-structure; do
        sealed --image "$direct" --script "$v/machine/sealed-$sequence.json" --out "$out/sealed-$sequence.json"
        same "$d/machine/sealed-$sequence.json" "$out/sealed-$sequence.json"
    done
    mod replay record "$out/sealed-composition.json" "$out/standalone.cast"
    mod machine.audit --kernel64 "$scratch/direct/kernel64.elf" --transcript "$out/sealed-composition.json" --out "$out/numerical-path.json"
    same "$d/machine/numerical-path.json" "$out/numerical-path.json"
    mod machine.profile --image "$direct" --out "$out/latency.json"
    mod replay hardware latency "$d/machine/latency.json" "$out/latency.json"
    mod machine.checkpoint --image "$direct" --store "$scratch/notebook.state" --out "$out/checkpoint.json"
    same "$d/machine/checkpoint.json" "$out/checkpoint.json"
    for policy in 0 1 2 3 4 5 6; do
        current="$direct"; if [[ $policy -lt 2 ]]; then current="$old_release/reflex-v11.elf"; fi
        workers=()
        for ((i=0;i<jobs;i++)); do
            mod study.guest --image "$current" --out "$out/study" --mode "$policy" --start "$i" --step "$jobs" &
            workers+=("$!")
        done
        failed=0
        for worker in "${workers[@]}"; do wait "$worker" || failed=1; done
        if [[ $failed != 0 ]]; then echo "Guest policy $policy failed." >&2; exit 1; fi
    done
    mod study.trace --image "$direct" --out "$s" --replay
    mod study.replay --prior "$s" --fresh "$out/study" --modes 0,1,2,3,4,5,6
    mod study.analysis --out "$out/study" --modes 0,1,2,3,4,5,6 --compare "$s"
    mod verification.probes --records "$out/study" --verification "$d/verification" --image "$direct" --out "$out/proof-probes.json.gz" --check-against "$d/verification/proof-probes.json.gz" --jobs "$jobs"
    for memory in 0 1 2 3; do
        mod machine.cohort --image "$direct" --folder "$out/cohort" --mode "$memory"
    done
    mod machine.cohort --audit "$e10" --folder "$out/cohort"
    same "$d/machine/cohort" "$out/cohort"
    same "$d/machine/cohort/support.json" "$out/cohort/support.json"
fi
if [[ $mode == firmware || $mode == all ]]; then
    bash "$v/build.sh" "$scratch/firmware" firmware
    zstd -dq "$release/reflex-v12-uefi.img.zst" -o "$scratch/public.img"
    mod machine.firmware --kernel "$scratch/firmware/reflex-v12.elf" --loader-dir "${REFLEX_V12_LIMINE:-$scratch/limine}" --out "$scratch/rebuilt.img"
    cmp "$scratch/public.img" "$scratch/rebuilt.img"
    "$py" -S -m experiments.native_modality_v10.machine.image_info --image "$release/reflex-v12.elf" --firmware-image "$scratch/firmware/reflex-v12.elf" --out "$out/layouts.json"
    same "$d/machine/layouts.json" "$out/layouts.json"
    sealed --image "$scratch/rebuilt.img" --script "$v/machine/sealed-composition.json" --firmware-dir "$ovmf" --out "$out/sealed-firmware.json"
    same "$d/machine/sealed-firmware.json" "$out/sealed-firmware.json"
    mod machine.ram --image "$release/reflex-v12.elf" --medium "$scratch/rebuilt.img" --firmware-dir "$ovmf" --out "$out/ram.json"
    mod replay hardware ram "$d/machine/ram.json" "$out/ram.json"
fi
if [[ $mode == all ]]; then
    mod machine.summary --folder "$out" --out "$out/notebook-summary.json"
    same "$d/machine/notebook-summary.json" "$out/notebook-summary.json"
fi
mod metrics --data "$d" --out "$v/results/metrics.json" --check
echo "Reflex v12 $mode replay passed."
