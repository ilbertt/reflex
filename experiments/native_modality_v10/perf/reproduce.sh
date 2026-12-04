#!/usr/bin/env bash
# Execute from any directory after restoring the public v9 Q8 and research data.
set -eo pipefail
cd "$(dirname "$0")/../../.."
m=experiments.native_modality_v10.perf
old=experiments/native_modality_v9
quant=${REFLEX_V9_QUANT:-$old/.runs/q8}
evidence=${REFLEX_V9_DATA:-$old/.runs/evidence}
py=${REFLEX_V10_PYTHON:-python3}
out=${1:?pass an output directory}
mkdir -p "$out"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
"$py" -m experiments.native_modality_v9.infer.native --export "$quant" --out "$scratch/v9-native"
for mode in baseline reuse rowblock; do
    flags=()
    if [[ $mode != reuse ]]; then flags+=(--cold); fi
    if [[ $mode == rowblock ]]; then flags+=(--rowblock); fi
    "$py" -m "$m.build" native --quant "$quant" --out "$scratch/native-$mode" "${flags[@]}"
    "$py" -m "$m.build" guest --quant "$quant" --evidence "$evidence" --out "$scratch/guest-$mode" "${flags[@]}"
    compare=()
    if [[ $mode != baseline ]]; then compare=(--prior "$out/baseline/records.json.gz"); fi
    "$py" -m "$m.bench" --lib "$scratch/native-$mode/v10-profiler.so" --image "$scratch/guest-$mode/reflex-v9.elf" \
      --original "$scratch/v9-native/reflex9-lm.so" --v9-evidence "$evidence" --out "$out/$mode" "${compare[@]}"
done
"$py" -m "$m.paired" --cold "$scratch/guest-baseline/reflex-v9.elf" --block "$scratch/guest-rowblock/reflex-v9.elf" --out "$out/rowblock/paired.json"
linux=()
if [[ -n ${REFLEX_V10_LINUX:-} ]]; then linux=(--linux "$REFLEX_V10_LINUX"); fi
"$py" -m "$m.verify" --records "$out" --lib "$scratch/native-reuse/v10-profiler.so" --original "$scratch/v9-native/reflex9-lm.so" --evidence "$evidence" "${linux[@]}" --out "$out/verified.json"
