#!/usr/bin/env bash
# Run in a fresh extracted Git tree with exports; reuse only the pinned base and environment.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=${1:?supply a fresh output directory}
original=${2:?supply the original screening checkpoint root}
source_demo=${3:?supply the archived successful demonstration ID}
mkdir "$dest"
py=${REFLEX_V2_PYTHON:-/tmp/reflex-v1/venv/bin/python}
base=${REFLEX_V2_BACKBONE:-/tmp/reflex-v1/qwen}
cargo build --release --locked --manifest-path ../native_computational_abi/Cargo.toml
cargo build --release --locked --manifest-path ../native_modality_v1/bridge/Cargo.toml
"$py" -m pytest -q .
"$py" infra/verify_model_exports.py --backbone "$base" --root "$original" --out "$dest/exports.json"
"$py" train.py --method direct --seed 42 --until 100 --backbone "$base" --out "$dest/pilot"
"$py" infra/same_training.py "$original/direct-42-300/step-100" "$dest/pilot" --out "$dest/determinism.json"
winner=$("$py" -c 'import json;print(json.load(open("results/selection.json"))["winner"])')
"$py" evaluation/demo.py --backbone "$base" --adapter "adapters/$winner.safetensors" \
  --id "$source_demo" --out "$dest/demo" --max-tokens 384
cmp "$dest/demo/new/program.rabi" "results/demos/$source_demo/new/program.rabi"
cmp "$dest/demo/new/program.bin" "results/demos/$source_demo/new/program.bin"
"$py" - "$dest/demo/verification.json" "results/demos/$source_demo/verification.json" <<'PY'
import json
import sys
fresh,published=[json.load(open(p)) for p in sys.argv[1:]]
assert fresh["functional_pass"] and published["functional_pass"]
for field in ("inspection","modification"):
    assert fresh[field]["generated_ids"]==published[field]["generated_ids"]
print("Repeated fresh generation, inspection, personalization and model-free resumption.")
PY
