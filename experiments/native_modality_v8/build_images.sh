#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
v=experiments/native_modality_v8
m=experiments.native_modality_v8
v7=experiments/native_modality_v7/.runs/evidence
py=${REFLEX_V8_PYTHON:-python3}
out=${1:?pass an output directory}
data=${2:-$v/.runs/evidence}
storage=${REFLEX_TRANSFORMER_STORE:-$v/.runs/transformer-source}
mkdir -p "$out"
"$py" -m "$m.neural.export" --v7 "$v7" --out "$out/params-base"
"$py" -m "$m.neural.export" --v7 "$v7" --constructor "$data/intent/paired-42" --out "$out/params-improved"
"$py" -m "$m.machine.build" --weights "$out/params-base" --out-dir "$out/base"
"$py" -m "$m.machine.build" --weights "$out/params-base" --quantities "$v/intent" --out-dir "$out/normalized"
"$py" -m "$m.machine.build" --weights "$out/params-improved" --quantities "$v/intent" --out-dir "$out/improved"
"$py" -m "$m.transformer.export" --source "$storage" --out "$out/trans" --evidence "$data/transformer"
"$py" -m "$m.machine.build" --weights "$out/params-base" --transform-dir "$out/trans" --out-dir "$out/transformer"
