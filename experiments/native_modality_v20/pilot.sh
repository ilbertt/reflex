#!/usr/bin/env bash
# Boat only. Supply the verified historical replay and a fresh output directory.
set -euo pipefail
cd "$(dirname "$0")/../.."
baseline=${1:?v19 replay directory}
out=${2:?new absolute path}
[[ "$out" == /* && "$baseline" == /* ]]
python3 - "$baseline/verification.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
assert r['commit']=='5d272dcf84e9783f68e5777161d7a360c02c4be8'
assert r['contexts']==30 and r['retained_cuts']==15 and r['recovered_media_commits']==60
PY
mkdir "$out"
p=experiments.native_modality_v20
REFLEX_R20_FULL=1 python3 -m unittest -v "$p.test_regions" "$p.test_seal" "$p.test_search" "$p.test_trial" "$p.test_text_judge"
python3 -m "$p.seal" "$out/sealed"
sha256sum "$out/sealed/manifest.json"
python3 -m "$p.corpus" "$out/sealed/blocked.json" "$out/train"
python3 - "$out/sealed" <<'PY'
from pathlib import Path
import sys
from experiments.native_modality_v19.judge import read
from experiments.native_modality_v20.seal import check_holdouts
d=Path(sys.argv[1])
print(check_holdouts(read(d/'private.json'),read(d/'blocked.json')))
PY
python3 -m "$p.calibrate" "$out/sealed/calibration.json" "$out/train" "$out/calibration"
sha256sum "$out/train/"*.json "$out/calibration/pilot.json"
