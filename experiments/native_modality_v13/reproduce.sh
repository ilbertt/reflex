#!/usr/bin/env bash
# Run from any directory. Restored evidence is immutable; new measurements go in a separate directory.
set -euo pipefail
cd "$(dirname "$0")/../.."
pkg=experiments.native_modality_v13
v=experiments/native_modality_v13
mode=${1:-all}
case "$mode" in restore|host|source|build|study|machine|firmware|strict|all) ;; *) echo 'Expected restore, host, source, build, study, machine, firmware, strict or all.' >&2; exit 2;; esac
py=${REFLEX_V13_PYTHON:-python3}
py=$("$py" -c 'import sys;print(sys.executable)')
export PATH="$(dirname "$py"):$PATH"
if [[ $(uname -s) == Darwin ]] && command -v brew >/dev/null; then
    brewroot=$(brew --prefix)
    export PATH="$brewroot/opt/llvm/bin:$brewroot/opt/lld/bin:$PATH"
fi
mkdir -p "$v/.runs"
data="$PWD/$v/.runs/evidence"
release="$PWD/$v/.runs/release"
historical="$PWD/experiments"
e10="$historical/native_modality_v10/.runs/evidence"
e11="$historical/native_modality_v11/.runs/evidence"
e12="$historical/native_modality_v12/.runs/evidence"
v11_image="$historical/native_modality_v11/.runs/release/reflex-v11.elf"
out=${REFLEX_V13_OUTPUT:-$(mktemp -d "$PWD/$v/.runs/replay.XXXXXX")}
mkdir -p "$out"; out=$(cd "$out" && pwd -P)
case "$out/" in "$data/"*|"$release/"*) echo 'Choose a fresh output directory outside immutable evidence.' >&2; exit 2;; esac
if [[ $mode != restore && -n $(ls -A "$out") ]]; then
    echo "Choose an empty REFLEX_V13_OUTPUT directory so every requested live run starts fresh." >&2; exit 2
fi
store=${REFLEX_V13_STORE:-$out/store}
export REFLEX_V13_PYTHON="$py" REFLEX_V13_DATA="$e10"
export REFLEX_V13_QUANT="${REFLEX_V13_QUANT:-$historical/native_modality_v10/.runs/q8}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mod(){ local name=$1;shift;"$py" -m "$pkg.$name" "$@"; }
for version in 10 11 12 13; do
    group="native_modality_v$version"
    "$py" scripts/restore_research_artifacts.py "$group" --manifest "experiments/$group/results/artifact-manifest.json" --store "$store"
done
"$py" -S -m experiments.native_modality_v11.assets --dest "$(dirname "$v11_image")" --only reflex-v11.elf
"$py" -S -m "$pkg.assets" restore --dest "$release" --base "$v11_image"
mod replay q8 "$v11_image" "$REFLEX_V13_QUANT" "$e10/infer/layout.json"
mod replay freeze "$v/study"
if [[ $mode == restore ]]; then echo "Restored $release"; exit 0; fi
mkdir -p "$out/audit" "$out/guidance"
hist=(--v10 "$e10" --v11 "$e11" --v12 "$e12")
if [[ $mode == host || $mode == all ]]; then
    mod guidance.counterfactual_test > "$out/guidance/counterfactual-test.json"
    mod guidance.train --historical "$historical" --out "$out/guidance"
    for artifact in weights.h training.json; do
        cmp "$out/guidance/$artifact" "$v/guidance/$artifact"
    done
    cmp "$out/guidance/row-digests.json" "$data/guidance/row-digests.json"
    mod guidance.export --header "$v/guidance/weights.h" --out "$data/guidance/reflex-v13-search-policy.safetensors" --check
    mod audit.history "${hist[@]}" --out "$data/audit/history.json" --check
    mod audit.coarse --out "$v/guidance/blocked-topologies.json" --audit "$data/audit/coarse.json" --check
    mod audit.holdout "${hist[@]}" --out "$v/guidance/blocked-rows.json" --check
    mod audit.components --historical "$historical" --out "$data/audit/components.json" --check
    mod audit.alias --historical "$historical" --out "$data/audit/alias.json" --check
    mod audit.score --records "$data/study" --out "$data/audit" --check
    mod audit.sequence --lifetime "$data/machine/lifetime" --out "$data/audit/sequence.json" --check
    mod audit.queues --trace "$data/study/trace-C.json.gz" --out "$data/audit/queues.json.gz" --check
    mod audit.reviews --records "$data/study" --out "$data/audit" --check
    mod audit.outcomes --records "$data/study" --out "$data/audit/outcomes.json.gz" --check
    mod study.timing --primary "$data/study" --out "$data/timing" --check
    mod study.strict --primary "$data/study" --strict "$data/strict/study" --check
    mod audit.strict_certificates --records "$data/strict/study" --out "$data/strict/certificates.json.gz" --check
    mod guidance.export --header "$data/strict/learned/weights.h" --out "$data/strict/reflex-v13-strict-search-policy.safetensors" --check
    mod study.replay --out "$data/study" --check
    mod study.trace --out "$data/study" --check
    mod replay guidance "$data/guidance/historical-queue.json.gz" "$data/guidance/historical-queue-readout.json"
    mod study.splits "${hist[@]}" --out "$out/audit/splits.json"
    mod replay same "$data/study/splits.json" "$out/audit/splits.json"
    mod machine.leakage "${hist[@]}" --out "$out/audit/lifetime-leakage.json"
    mod replay same "$data/machine/lifetime-leakage.json" "$out/audit/lifetime-leakage.json"
    mkdir -p "$out/archived-study"
    cp -R "$data/study/." "$out/archived-study/"
    mod study.analysis --out "$out/archived-study"
    mod replay same "$data/study/summary.json" "$out/archived-study/summary.json"
    mod replay same "$data/study/rows.json.gz" "$out/archived-study/rows.json.gz"
fi
if [[ $mode == source || $mode == all ]]; then
    src=${REFLEX_V13_SOURCE:-$v/.runs/source/qwen}
    "$py" -m experiments.native_modality_v9.infer.source qwen "$src"
    default_device=cpu; if [[ $(uname -s) == Darwin ]]; then default_device=mps; fi
    mod study.textual --source "$src" --out "$data/study/text.json.gz" --device "${REFLEX_V13_TORCH_DEVICE:-$default_device}" --replay
fi
direct="$release/reflex-v13.elf"
disk="$release/reflex-v13-uefi.img"
if [[ $mode == build || $mode == all ]]; then
    bash "$v/build.sh" "$out/build/direct" standalone
    direct="$out/build/direct/reflex-v13.elf";cmp "$direct" "$release/reflex-v13.elf"
    bash "$v/build.sh" "$out/build/firmware" firmware
    mod machine.firmware --kernel "$out/build/firmware/reflex-v13.elf" --loader-dir "${REFLEX_V13_LIMINE:-$v/.runs/limine}" --out "$out/reflex-v13-uefi.img"
    cmp "$out/reflex-v13-uefi.img" "$disk";disk="$out/reflex-v13-uefi.img"
fi
if [[ $mode == machine || $mode == build || $mode == all ]]; then
    bash "$v/build.sh" "$out/build/fixture" fixture
    mkdir -p "$out/machine"
    mod machine.verify --fixture --image "$out/build/fixture/reflex-v13-mechanism.elf" --out "$out/machine/fixture.json"
    mod replay machine "$data/machine" "$out/machine"
fi
if [[ $mode == study || $mode == all ]]; then
    fresh="$out/study"
    mkdir -p "$fresh"
    cp "$data/study/text.json.gz" "$data/study/text-timing.json" "$data/study/splits.json" "$fresh/"
    jobs=${REFLEX_V13_JOBS:-2}
    case "$jobs" in 1|2|3|4|5|6) ;; *) echo 'REFLEX_V13_JOBS must be 1 through 6.' >&2; exit 2;; esac
    core=A,B,C,D,multistart,D-grammar
    extra=no-review,v11-review,v12-review,adaptive-review,fixed-actions,permuted-prompt,permuted-feedback
    workers=()
    for ((i=0;i<jobs;i++)); do
        REFLEX_V13_RAM=768M mod study.guest --image "$direct" --out "$fresh" --arms "$core,$extra" --budgets exec --start "$i" --step "$jobs" &
        workers+=("$!")
    done
    failed=0
    for worker in "${workers[@]}"; do wait "$worker" || failed=1; done
    if [[ $failed != 0 ]]; then echo 'An execution-budget shard failed.' >&2; exit 1; fi
    REFLEX_V13_RAM=768M mod study.solo --out "$fresh/wall-isolation.json" -- "$py" -m "$pkg.study.guest" --image "$direct" --out "$fresh" --arms "$core" --budgets wall
    mod study.timing --primary "$fresh" --out "$out/timing" --image "$direct"
    mod study.replay --out "$fresh"
    REFLEX_V13_RAM=768M mod study.trace --out "$fresh" --image "$direct"
    mod study.analysis --out "$fresh"
    mod replay study "$data/study" "$fresh" "$out/equal-budget-replay.json"
    mod audit.score --records "$fresh" --out "$out/audit"
    mod audit.witnesses --records "$fresh" --proof "$out/audit/certificates.json.gz" --image "$direct" --out "$out/audit/protected-witnesses.json.gz" --check-against "$data/audit/protected-witnesses.json.gz"
fi
ovmf=${REFLEX_V13_OVMF:-${brewroot:-/usr}/share/qemu}
if [[ $mode == machine || $mode == all ]]; then
    mod guidance.diagnostic --image "$direct" --out "$out/guidance"
    mod replay guidance "$out/guidance/historical-queue.json.gz" "$data/guidance/historical-queue-readout.json"
    if [[ $mode == all ]]; then
        bash "$v/machine/replay.sh" "$direct" "$out/machine" "$disk" "$ovmf"
        mod machine.numerical --kernel64 "$out/build/direct/kernel64.elf" --transcript "$out/machine/sealed-direct.json" --out "$out/machine/numerical-path.json"
        mod replay same "$data/machine/numerical-path.json" "$out/machine/numerical-path.json"
    else
        bash "$v/machine/replay.sh" "$direct" "$out/machine"
    fi
    mod replay machine "$data/machine" "$out/machine"
fi
if [[ $mode == firmware ]]; then
    mkdir -p "$out/machine"
    "$py" -S -m "$pkg.machine.sealed" --image "$disk" --firmware-dir "$ovmf" --script "$v/machine/sealed-records.json" --out "$out/machine/sealed-uefi.json"
    mod replay machine "$data/machine" "$out/machine"
fi
if [[ $mode == strict || $mode == all ]]; then
    bash "$v/guidance/strict/replay.sh" "$out/strict"
fi
mod metrics --data "$data" --out "$v/results/metrics.json" --check
echo "Reflex v13 $mode completed; replay evidence at $out"
