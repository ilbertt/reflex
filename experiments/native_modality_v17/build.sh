#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
v=experiments/native_modality_v10
v11=experiments/native_modality_v11
v12=experiments/native_modality_v12
v13=experiments/native_modality_v13
v14=experiments/native_modality_v14
v9=experiments/native_modality_v9
v8=experiments/native_modality_v8
d=${REFLEX_V17_DATA:-${REFLEX_V11_DATA:-${REFLEX_V10_DATA:-$v/.runs/evidence}}}
q=${REFLEX_V17_QUANT:-${REFLEX_V11_QUANT:-${REFLEX_V10_QUANT:-${REFLEX_V9_QUANT:-$v/.runs/q8}}}}
py=${REFLEX_V17_PYTHON:-${REFLEX_V11_PYTHON:-${REFLEX_V10_PYTHON:-python3}}}
out=${1:?pass an output directory}
mode=${2:-standalone}
args=(--source "$v12/discovery/engine.c" --source "$v12/discovery/probes.c" --include "$v12/discovery" --include "$v/learn" --include "$v/perf" --include "$v/recall" --include "$v9/abi" --include "$v9/infer" --include "$d/compact" --include "$d/infer"
      --source "$v11/gen/bridge.c" --source "$v11/gen/candidates.c" --source "$v11/search/choose.c" --source "$v/router/compact.c" --source "$v/perf/lm.c" --source "$v9/infer/bpe.c"
      --source "$v9/abi/objects.c" --source "$v8/neural/features.c" --source "$v8/neural/hash.c" --source "$v/learn/decode.c" --source "$v/recall/recall.c"
      --asset "lm_weights=$q/weights.bin" --asset "lm_vocab=$q/vocab.bin" --asset "v8_weights=$d/compact/weights.bin"
      --asset "v10_foundation_head=$d/learn/foundation.bin" --asset "v10_compact_head=$d/learn/compact.bin" --asset "v10_distill_head=$d/learn/distilled.bin"
      --asset "v10_router=$d/router/router.bin" --asset "v10_recall=$d/recall/recall.bin" --asset "v10_link_head=$d/learn/link/head.bin"
      --flag=-DV10_LINK_HEAD --flag=-mssse3 --flag=-fno-math-errno)
case "$mode" in standalone) ;; firmware) args+=(--firmware-layout);; fixture|fixture-firmware) args=(--fixture --source "$v11/search/choose.c" --source "$v12/discovery/engine.c" --source "$v12/discovery/probes.c" --include "$v12/discovery");; *) exit 2;; esac
if [[ "$mode" == fixture-firmware ]]; then args+=(--firmware-layout); fi
args+=(--source "$v14/guidance/policy.c" --source "$v14/guidance/operands.c" --source "$v13/guidance/actions.c" --include "$v14/guidance")

builder=experiments.native_modality_v17.machine.build
if [[ ${3:-} == graph18 ]]; then builder=experiments.native_modality_v18.build; fi
if [[ ${3:-} == graph19 ]]; then builder=experiments.native_modality_v19.build; fi
if [[ ${3:-} == graph20 ]]; then builder=experiments.native_modality_v20.guest.build; fi
if [[ ${3:-} == graph21 ]]; then builder=experiments.native_modality_v21.guest.build; fi
if [[ ${3:-} == graph22 ]]; then builder=experiments.native_modality_v22.guest.build; fi
if [[ ${3:-} == graph23 ]]; then builder=experiments.native_modality_v23.guest.build; fi
if [[ ${3:-} == graph24 ]]; then builder=experiments.native_modality_v24.guest.build; fi
"$py" -m "$builder" --out-dir "$out" "${args[@]}"
