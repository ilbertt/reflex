#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
v=experiments/native_modality_v9
d=${REFLEX_V9_DATA:-$v/.runs/evidence}
q=${REFLEX_V9_QUANT:-$v/.runs/q8}
py=${REFLEX_V9_PYTHON:-python3}
out=${1:?pass an output directory}
mode=${2:-standalone}
args=(--include "$v/abi" --include "$v/infer" --include "$d/infer" --include "$v/learn"
      --source "$v/abi/objects.c" --source "$v/abi/apply.c" --source "$v/abi/bridge.c"
      --source "$v/infer/bpe.c" --source "$v/infer/lm.c" --source "$v/learn/head.c"
      --source "$v/predicates/predicate.c"
      --asset "lm_weights=$q/weights.bin" --asset "lm_vocab=$q/vocab.bin"
      --asset "v9_head_weights=$d/learn/head.bin" --asset "v9_pred_weights=$d/predicates/predicate.bin"
      --flag=-mssse3 --flag=-fno-math-errno)
case "$mode" in
    standalone) ;;
    diagnostic) args+=(--flag=-DV9_LAB_FIXTURE);;
    grammar) args+=(--flag=-DV9_LEGAL);;
    diagnostic-grammar) args+=(--flag=-DV9_LEGAL --flag=-DV9_LAB_FIXTURE);;
    firmware) args+=(--firmware-layout);;
    *) exit 2;;
esac
"$py" -m experiments.native_modality_v9.guest.build --out-dir "$out" "${args[@]}"
