#!/usr/bin/env bash
# Run only on Boat with the v19 prerequisites, outside the new experiment directory.
set -euo pipefail
out=${1:?new absolute path}
[[ "$out" == /* && ! -e "$out" ]]
mkdir "$out"
export GIT_TERMINAL_PROMPT=0 GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
unset GH_TOKEN GITHUB_TOKEN
tag=native-modality-v19-evidence
commit=5d272dcf84e9783f68e5777161d7a360c02c4be8
git -c credential.helper= clone --filter=blob:none --single-branch --no-checkout \
    --depth 1 --branch "$tag" https://github.com/ilbertt/reflex.git "$out/source"
cd "$out/source"
git sparse-checkout set --no-cone '/*' '!*.safetensors'
git checkout --quiet --detach "$tag"
git config core.hooksPath .githooks
test "$(git rev-parse HEAD)" = "$commit"
bash experiments/native_modality_v19/reproduce.sh "$out/run"
test -z "$(git status --porcelain)"
python3 - "$out/run/verification.json" "$commit" <<'PY'
import json, sys
from pathlib import Path
receipt = json.loads(Path(sys.argv[1]).read_bytes())
assert receipt['commit'] == sys.argv[2]
assert receipt['recovered_media_commits'] == 60 and receipt['retained_cuts'] == 15
assert receipt['legacy_crash_boots'] == 25
assert receipt['contexts']==30 and receipt['fixture']==129 and receipt['production']==57
print('Verified v19 replay', receipt['commit'])
PY
sha256sum "$out/run/verification.json"
