#!/usr/bin/env bash
# Execute from a source checkout with the published images already restored.
set -euo pipefail
cd "$(dirname "$0")/../../.."
pkg=experiments.native_modality_v13.machine
script=experiments/native_modality_v13/machine/sealed-records.json
image=${1:?path to direct ELF}
out=${2:?new output directory}
disk=${3:-}
firmware=${4:-}
mkdir -p "$out"
python3 -S -m "$pkg.sealed" --image "$image" --script "$script" --out "$out/sealed-direct.json"
python3 -m "$pkg.recording" --source "$out/sealed-direct.json" --out "$out/standalone.cast"
python3 -m "$pkg.checkpoint" --image "$image" --script "$script" --store "$out/record-workspace.state" --out "$out/checkpoint.json"
python3 -m "$pkg.profile" --image "$image" --script "$script" --out "$out/latency.json"
python3 -m "$pkg.verify" --image "$image" --out "$out/protection.json"
python3 -m "$pkg.lifetime" --image "$image" --out "$out/lifetime" --modes 0,1,2,3,4,5
python3 -m "$pkg.summary" --folder "$out/lifetime" --out "$out/lifetime-summary.json"
python3 -m "$pkg.stored_audit" --folder "$out/lifetime" --out "$out/stored-memory-audit.json"

if [[ -n "$disk" ]]; then
    python3 -S -m "$pkg.sealed" --image "$disk" --firmware-dir "${firmware:?OVMF firmware directory}" --script "$script" --out "$out/sealed-uefi.json"
fi
