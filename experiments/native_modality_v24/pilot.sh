#!/usr/bin/env bash
# Boat. No model or final answers needed for the systems checks.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=${1:?pass a new absolute scratch directory}
[[ "$d" == /* && ! -e "$d" ]]
mkdir "$d"
p=experiments.native_modality_v24
v=experiments/native_modality_v24
abi=experiments/native_modality_v16/abi
export LIVE_TEST="$d/core"
cc -std=c11 -O2 -Wall -Wextra -fsanitize=undefined -fno-sanitize-recover=all -I "$abi" "$v/core_test.c" "$abi/vm.c" -o "$LIVE_TEST"
python3 -m "$p.oracle" -v
python3 -m unittest -v "$p.test_live"
if test -f "$v/panel/frozen.json"; then
  python3 -m "$p.panel.judge"
  sha256sum "$v/panel/frozen.json" > "$d/panel.sha"
fi
"$TORCH_PYTHON" -c 'from experiments.native_modality_v24.provider import Provider'
python3 -m "$p.app" --help
sha256sum "$v"/*.py "$v"/guest/live_core.h >"$d/sources.sha"
