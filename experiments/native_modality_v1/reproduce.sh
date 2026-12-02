#!/usr/bin/env bash
# Full corpus reconstruction, test suite and saved model-output replay in a clean checkout.
set -euo pipefail
cd "$(dirname "$0")"
python3 ../../scripts/restore_research_artifacts.py native_modality_v1
if [[ ${1:-} == --train ]]; then
  # Recompute in a fresh directory, keeping the published measurements and adapters intact.
  work=$(mktemp -d "${TMPDIR:-/tmp}/reflex-v1-retrain.XXXXXX")
  tar -cf - --exclude=results --exclude=adapters --exclude=.cache --exclude=.runs \
    --exclude=target --exclude=__pycache__ --exclude=.pytest_cache -C .. native_modality_v1 \
    native_computational_abi/Cargo.toml native_computational_abi/Cargo.lock native_computational_abi/src \
    native_computational_abi/frame.py native_computational_abi/kernel.py native_computational_abi/convert.py \
    native_computational_abi/wire.py native_computational_abi/reference | tar -xf - -C "$work"
  cd "$work/native_modality_v1"
  export REFLEX_V1_CACHE="$work/training"
  echo "Fresh training run and checkpoints in $work"
  bash infra/setup.sh
  bash infra/fetch.sh
  bash infra/train_primary.sh
  bash infra/feedback_round.sh
  bash infra/extensions.sh
  bash infra/expanded_round.sh
  bash infra/preference_round.sh
  bash infra/language_round.sh
  bash infra/blind_round.sh
  "$REFLEX_V1_CACHE/venv/bin/python" metrics.py
  exit
fi
if [[ $(uname -s) == Darwin && -z ${SDKROOT:-} && -d /Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk ]]; then
  export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
fi
cargo build --manifest-path ../native_computational_abi/Cargo.toml --release --locked
cargo build --manifest-path bridge/Cargo.toml --release --locked
mkdir -p .cache
if [[ -n ${REFLEX_V1_PYTHON:-} ]]; then
  py=$REFLEX_V1_PYTHON
else
  python3 -m venv .cache/venv
  py="$PWD/.cache/venv/bin/python"
  "$py" -m pip install -q -r requirements.txt
fi
run=$(mktemp -d "$PWD/.cache/replay.XXXXXX")
"$py" -m pytest -q tests
"$py" corpus.py --out "$run/dataset" --workers 4
cmp dataset/verified.jsonl "$run/dataset/verified.jsonl"
"$py" expand.py build --base "$run/dataset/verified.jsonl" --challenge dataset/challenge.jsonl --dataset-dir "$run/dataset"
cmp dataset/expansion.jsonl "$run/dataset/expansion.jsonl"
"$py" edit_control.py dataset --out "$run/edits.jsonl"
cmp dataset/edits.jsonl "$run/edits.jsonl"
"$py" replay_results.py
echo "Verified $run"
