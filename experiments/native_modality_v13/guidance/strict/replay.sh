#!/usr/bin/env bash
# The public restore step supplies previous evidence, model tensors and primary comparisons.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
v=experiments/native_modality_v13
pkg=experiments.native_modality_v13
evidence="$PWD/$v/.runs/evidence"
out=${1:?pass an empty supplemental output directory}
mkdir -p "$out"; out=$(cd "$out" && pwd -P)
if [[ -n $(ls -A "$out") ]]; then echo "Use an empty supplemental output directory." >&2; exit 2; fi
py=${REFLEX_V13_PYTHON:-python3}
py=$("$py" -c 'import sys;print(sys.executable)')
export REFLEX_V13_PYTHON="$py" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [[ $(uname -s) == Darwin ]] && command -v brew >/dev/null; then
    brewroot=$(brew --prefix)
    export PATH="$brewroot/opt/llvm/bin:$brewroot/opt/lld/bin:$PATH"
fi
"$py" -m "$pkg.guidance.train" --historical "$PWD/experiments" --blocked-topologies "$v/guidance/blocked-topologies.json" --out "$out/learned"
for file in weights.h row-digests.json training.json topology-report.json; do
    cmp "$out/learned/$file" "$evidence/strict/learned/$file"
done
"$py" -m "$pkg.guidance.strict.build" --weights "$out/learned/weights.h" --root "$PWD" --out "$out/direct"
cmp "$out/direct/strict-image.json" "$evidence/strict/strict-image.json"
export REFLEX_V13_RAM=768M
elf="$out/direct/reflex-v13.elf"
"$py" -m "$pkg.study.guest" --image "$elf" --out "$out/study" --arms C --budgets exec
"$py" -m "$pkg.study.solo" --out "$out/study/wall-concurrency.json" -- "$py" -m "$pkg.study.guest" --image "$elf" --out "$out/study" --arms C --budgets wall
"$py" -m "$pkg.study.strict" --primary "$evidence/study" --strict "$out/study"
"$py" -m "$pkg.replay" study "$evidence/strict/study" "$out/study" "$out/paired-replay.json"
