#!/usr/bin/env bash
# Boat. No learned parameters or test outcomes enter the reference freeze.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=${1:?new absolute directory}
[[ "$d" == /* ]]
mkdir "$d"
p=experiments.native_modality_v19
v=experiments/native_modality_v19
python3 -c 'assert __debug__'
python3 -m "$p.bench" "$d/pairs.json" > "$d/bench.json"
python3 -m unittest -v "$p.test_bench" "$p.test_protocol" "$p.guest.test_lower"
python3 -m "$p.guest.goals" > "$d/witness.json"
python3 -m "$p.verify" "$d/pairs.json" "$d/verification.json"
python3 -m "$p.mutations" "$d/pairs.json" "$d/mutations.json"
python3 -m "$p.freeze" "$d"
for result in freeze verification mutations witness bench record; do
  cmp "$d/$result.json" "$v/results/$result.json"
done
python3 -m "$p.controls" "$d/pairs.json" "$d/controls"
cc -std=c11 -O2 -shared -fPIC experiments/native_modality_v16/abi/vm.c -o "$d/machine.so"
sha256sum "$d"/*.json "$d/machine.so"
