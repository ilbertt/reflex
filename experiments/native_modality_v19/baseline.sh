#!/usr/bin/env bash
# Execute only on an authorized Boat host with the v18.1 prerequisites installed.
set -euo pipefail
out=${1:?pass a new absolute scratch directory}
[[ "$out" == /* && ! -e "$out" ]]
mkdir "$out"
export GIT_TERMINAL_PROMPT=0 GIT_CONFIG_GLOBAL=/dev/null
unset GH_TOKEN GITHUB_TOKEN
tag=native-modality-v18.1-evidence
commit=a5aee48f6ee7bba20a88b85b94077d84277d7cae
git -c credential.helper= clone --filter=blob:none --single-branch --no-checkout \
    --depth 1 --branch "$tag" https://github.com/ilbertt/reflex.git "$out/source"
cd "$out/source"
git sparse-checkout set --no-cone '/*' '!*.safetensors'
git checkout --quiet --detach "$tag"
git config core.hooksPath .githooks
test "$(git rev-parse HEAD)" = "$commit"
bash experiments/native_modality_v18/reproduce.sh "$out/run"
test -z "$(git status --porcelain)"
python3 - "$out/run/verification.json" "$commit" <<'PY'
import json
import sys
from pathlib import Path
receipt = json.loads(Path(sys.argv[1]).read_bytes())
assert receipt['commit'] == sys.argv[2]
assert receipt['captured_flush']['commits'] == 60
assert receipt['captured_flush']['recovered_copies'] == 3
assert len(receipt['retention']) == 20
assert sum(r['version']==18 and r['prior_status']==0 for r in receipt['retention']) == 15
assert receipt['guest']['graph/seen']['result'] == 13
assert receipt['guest']['graph/seen']['restored_forwards'] == 0
assert not receipt['guest']['graph/primary']['success']
assert receipt['contexts']==30 and receipt['fixture']==129 and receipt['production']==57
print('Verified v18.1 baseline',receipt['commit'])
PY
sha256sum "$out/run/verification.json"
