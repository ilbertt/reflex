#!/usr/bin/env bash
# Four stages allow independent hosts for fitting, execution and offline checking.
set -euo pipefail
cd "$(dirname "$0")/../.."
pkg=experiments.native_modality_v14
v="$PWD/experiments/native_modality_v14"
mode=${1:-host}
case "$mode" in
    restore|host|live|verify) ;;
    *) echo "Expected restore, host, live or verify." >&2; exit 2 ;;
esac
py=${REFLEX_V14_PYTHON:-python3}
export REFLEX_V14_PYTHON="$py"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export REFLEX_V14_DATA="${REFLEX_V14_DATA:-$PWD/experiments/native_modality_v10/.runs/evidence}"
export REFLEX_V14_QUANT="${REFLEX_V14_QUANT:-$PWD/experiments/native_modality_v10/.runs/q8}"
runs="$v/.runs"
data=${REFLEX_V14_EVIDENCE:-$runs/evidence}
release=${REFLEX_V14_RELEASE:-$runs/release}
out=${REFLEX_V14_OUTPUT:-$runs/replay}
base="$PWD/experiments/native_modality_v11/.runs/release/reflex-v11.elf"
direct="$release/reflex-v14.elf"
disk="$release/reflex-v14-uefi.img"
scripts="$data/machine/scripts"
fixture="$data/machine/reflex-v14-mechanism.elf"
mod() { local name=$1; shift; "$py" -m "$pkg.$name" "$@"; }

"$py" - "$v/FROZEN.sha256" "$out" "$data" "$release" <<'PY'
import hashlib,sys
from pathlib import Path
if not __debug__ or sys.version_info < (3,11):
    sys.exit("Use Python >=3.11 with assertions enabled")
freeze,out,data,release = map(lambda s: Path(s).resolve(),sys.argv[1:])
for line in freeze.read_text().splitlines():
    sha,name = line.split()
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == sha, name
for root in (data,release):
    if out.is_relative_to(root) or root.is_relative_to(out):
        sys.exit("Replay output and immutable inputs must be separate")
PY

if [[ $mode == restore ]]; then
    for version in 10 11 12 13 14; do
        group="native_modality_v$version"
        "$py" scripts/restore_research_artifacts.py "$group" \
            --manifest "experiments/$group/results/artifact-manifest.json" \
            --store "${REFLEX_V14_STORE:-$runs/store}"
    done
    "$py" -S -m experiments.native_modality_v11.assets --dest "$(dirname "$base")" --only reflex-v11.elf
    "$py" -S -m "$pkg.assets" restore --dest "$release" --base "$base"
    "$py" -S -c 'from experiments.native_modality_v12.assets import model_files
from pathlib import Path
import sys
model_files(*map(Path,sys.argv[1:]))' "$base" "$REFLEX_V14_QUANT" "$REFLEX_V14_DATA/infer/layout.json"
    echo "Restored historical research, v14 evidence and media."
    exit 0
fi

if [[ $mode == host ]]; then
    work="$out/host"
    mkdir -p "$work"/{guidance,study,machine}
    "$py" -m unittest "$pkg.study.test_study"
    "${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Werror "$v/machine/table.c" "$v/machine/table_test.c" -o "$work/table-test"
    "$work/table-test"
    mod audit.history --historical experiments --out "$data/audit/history.json" --blocked "$v/guidance/blocked-rows.json" --check
    mod guidance.verify --evidence "$data/guidance"
    if [[ ${REFLEX_V14_SKIP_TRAIN:-0} == 1 ]]; then
        echo "Skipping refit. Only archived rankers verified." >&2
    else
        mod guidance.train --historical experiments --out "$work/guidance"
        for name in weights.h policy.safetensors row-digests.json training.json diagnostics.json; do
            cmp "$work/guidance/$name" "$data/guidance/$name"
        done
        cmp "$work/guidance/weights.h" "$v/guidance/weights.h"
    fi
    mod guidance.readout --traces "$data/guidance/traces" --out "$work/guidance/readout.json"
    cmp "$work/guidance/readout.json" "$data/guidance/readout.json"
    mod study.report --out "$data/study" --metrics "$work/study/summary.json" --detail "$work/study/detail.json.gz"
    mod audit.certify --study "$data/study" --out "$work/study/certificates.json.gz"
    mod study.replay host --out "$work" --data "$data" --release "$release"
    bash "$v/build.sh" "$work/build/direct" standalone
    cmp "$work/build/direct/reflex-v14.elf" "$direct"
    bash "$v/build.sh" "$work/build/fixture" fixture
    cmp "$work/build/fixture/reflex-v14-mechanism.elf" "$fixture"
    bash "$v/build.sh" "$work/build/firmware" firmware
    mod machine.firmware --kernel "$work/build/firmware/reflex-v14.elf" --loader-dir "${REFLEX_V14_LIMINE:-$runs/limine}" \
        --out "$work/build/reflex-v14-uefi.img"
    cmp "$work/build/reflex-v14-uefi.img" "$disk"
    "$py" -S -m experiments.native_modality_v10.machine.image_info \
        --image "$work/build/direct/reflex-v14.elf" --firmware-image "$work/build/firmware/reflex-v14.elf" \
        --out "$work/machine/layout.json"
fi

if [[ $mode == live ]]; then
    for part in machine study guidance; do
        if [[ -e "$out/$part" ]]; then
            echo "Preserving $out/$part. Choose fresh REFLEX_V14_OUTPUT." >&2
            exit 2
        fi
    done
    mkdir -p "$out"/{machine,study,guidance}
    ovmf=${REFLEX_V14_OVMF:-/usr/share/OVMF}
    if [[ -f "$ovmf/OVMF_CODE_4M.fd" && -f "$ovmf/OVMF_VARS_4M.fd" ]]; then
        mkdir -p "$runs"
        stage=$(mktemp -d "$runs/ovmf.XXXXXX")
        ln -s "$(realpath "$ovmf/OVMF_CODE_4M.fd")" "$stage/edk2-x86_64-code.fd"
        ln -s "$(realpath "$ovmf/OVMF_VARS_4M.fd")" "$stage/edk2-i386-vars.fd"
        ovmf="$stage"
    fi
    for file in "$direct" "$disk" "$fixture" "$scripts"/{expenses,inventory}.script.json \
        "$ovmf/edk2-x86_64-code.fd" "$ovmf/edk2-i386-vars.fd"; do
        [[ -s "$file" ]] || { echo "Missing $file" >&2; exit 1; }
    done
    export REFLEX_V14_RAM="${REFLEX_V14_RAM:-768M}"
    mod machine.verify --image "$fixture" --out "$out/machine/fixture.json" --fixture
    mod machine.verify --image "$direct" --out "$out/machine/protection.json"
    mod machine.workflow --image "$direct" --scripts "$scripts" --out "$out/machine/direct"
    REFLEX_V14_RAM="${REFLEX_V14_UEFI_RAM:-2048M}" mod machine.workflow --image "$disk" \
        --firmware-dir "$ovmf" --scripts "$scripts" --out "$out/machine/uefi"
    mod machine.profile --image "$direct" --snapshot "$out/machine/direct/expenses.snapshot" --out "$out/machine/latency.json"
    mod guidance.readout --image "$direct" --traces "$out/guidance/traces"
    workers=${REFLEX_V14_JOBS:-6}
    [[ "$workers" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid worker count." >&2; exit 2; }
    pids=()
    for ((i=0;i<workers;i++)); do
        mod study.guest --image "$direct" --out "$out/study" --budget exec --start "$i" --step "$workers" &
        pids+=("$!")
    done
    failed=0
    for worker in "${pids[@]}"; do wait "$worker" || failed=1; done
    if ((failed)); then echo "Execution shard failed." >&2; exit 1; fi
    "$py" -m experiments.native_modality_v13.study.solo --out "$out/study/wall-isolation.json" --clock-check -- \
        "$py" -m "$pkg.study.guest" --image "$direct" --out "$out/study" --budget wall
    echo "Collected live evidence at $out"
    exit 0
fi

if [[ $mode == verify ]]; then
    work="$out"
    mod guidance.readout --traces "$work/guidance/traces" --out "$work/guidance/readout.json"
    cmp "$work/guidance/readout.json" "$data/guidance/readout.json"
    mod study.report --out "$work/study" --metrics "$work/study/summary.json" --detail "$work/study/detail.json.gz"
    mod audit.certify --study "$work/study" --out "$work/study/certificates.json.gz"
    mod study.replay verify --out "$work" --data "$data" --release "$release"
    evidence="$out"
else
    evidence="$data"
fi

build=${REFLEX_V14_BUILD:-$out/host/build}
for kind in direct uefi; do
    kernel=direct
    if [[ $kind == uefi ]]; then kernel=firmware; fi
    for flow in expenses inventory; do
        mod machine.numerical --kernel64 "$build/$kernel/kernel64.elf" \
            --transcript "$evidence/machine/$kind/$flow.json" --script "$scripts/$flow.script.json" \
            --out "$work/machine/$kind-$flow-numerical.json"
    done
done
mod metrics --data "$data" --out "$v/results/metrics.json" --check
echo "Reflex v14 $mode complete. Replay evidence at $work"
