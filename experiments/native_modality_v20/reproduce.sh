#!/usr/bin/env bash
# Boat. Fresh public checkout, clean scratch, verified predecessor.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=${1:?new absolute replay directory}
base=${2:?verified v19 run directory}
old=${3:?v19 checkout with v10 and v11 inputs}
[[ "$d" == /* && "$base" == /* && "$old" == /* && ! -e "$d" ]]
: "${QEMU_ROM:?absolute OVMF directory}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=experiments.native_modality_v20
v=experiments/native_modality_v20
url=https://github.com/ilbertt/reflex/releases/download/native-modality-v20-evidence
mkdir -p "$d"/{archive,downloads,preflight}
for n in 10 11; do
  dir=experiments/native_modality_v$n
  test -d "$old/$dir/.runs"
  if [[ ! -e "$dir/.runs" ]]; then
    mkdir "$dir/.runs"
    for input in "$old/$dir/.runs/"*; do ln -s "$input" "$dir/.runs/"; done
  fi
done
python3 - "$base" <<'PY'
import json,sys
from pathlib import Path
r=json.loads((Path(sys.argv[1])/'verification.json').read_bytes())
assert r['commit']=='5d272dcf84e9783f68e5777161d7a360c02c4be8'
assert r['retained_cuts']==15 and r['contexts']==30 and r['recovered_media_commits']==60
PY
while read -r hash file; do
  [[ "$file" =~ ^[a-zA-Z0-9._-]+$ ]]
  if [[ -n "${REFLEX_V20_CACHE:-}" ]]; then
    cp "$REFLEX_V20_CACHE/$file" "$d/downloads/"
  else
    curl -fsSL --retry 4 --proto '=https' --proto-redir '=https' "$url/$file" -o "$d/downloads/$file"
  fi
  echo "$hash  $d/downloads/$file" | sha256sum -c -
done < "$v/results/SHA256SUMS"
python3 -m experiments.native_modality_v19.audit "$d/downloads/"*.tgz "$d/downloads/"*.tar.gz
python3 -m "$p.guest.assets" restore "$d/downloads"
for name in research20 live20; do
  tar xzf "$d/downloads/$name.tgz" --no-same-owner -C "$d/archive"
done
tar xzf "$d/downloads/models20.tgz" --no-same-owner -C "$d"
cmp "$v/results/metrics.json" "$d/archive/metrics.json"
python3 -m "$p.seal" "$d/preflight/sealed"
cmp "$v/results/manifest.json" "$d/preflight/sealed/manifest.json"
python3 -m "$p.corpus" "$d/preflight/sealed/blocked.json" "$d/preflight/train"
cmp "$v/results/design.json" "$d/preflight/train/design.json"
python3 -m "$p.prepare" inputs "$d/preflight" "$base" "$d/in20"
cmp "$d/archive/in20/checksums.json" "$d/in20/checksums.json"
guest() {
  local g="$d/g20"
  bash "$v/guest/system.sh" build "$g" "$base" "$d/in20/high.json" || return 1
  for file in reflex-v20.elf reflex-v20-uefi.img; do cmp "$g/$file" "$d/downloads/$file" || return 1; done
  cmp "$g/model/guest.bin" "$d/archive/model/guest.bin" || return 1
  bash "$v/guest/system.sh" test "$g" "$base" || return 1
  bash "$v/guest/system.sh" live "$g" "$base" "$d/preflight/sealed/guest.json" || return 1
  cmp "$g/live20/summary.json" "$d/archive/live20/summary.json" || return 1
  bash "$v/guest/system.sh" legacy "$g" "$base"
}
guest > "$d/guest.log" 2>&1 &
job=$!
REFLEX_R20_FULL=1 python3 -m unittest -v "$p.test_regions" "$p.test_seal" "$p.test_trial" "$p.test_search" "$p.test_score_controls" "$p.test_text_judge"
python3 -m "$p.calibrate" "$d/preflight/sealed/calibration.json" "$d/preflight/train" "$d/preflight/calibration"
python3 -m "$p.prepare" repairs "$d/preflight" "$d/fit/development.json" "$d/repairs"
python3 -m "$p.reword" "$d/preflight/train/dev.json" "$d/alt"
python3 -m "$p.prepare" repairs "$d/alt" "$d/altpred.json" "$d/alt/repairs"
python3 - "$d" <<'PY'
from pathlib import Path
import json,sys
d=Path(sys.argv[1])
for path in ('repairs/training.json','alt/repairs/training.json'):
 def load(p):
  rows=json.loads(p.read_bytes())
  for r in rows:
   for k in ('compile_seconds','run_trace_seconds'): r['obs'].pop(k)
  return rows
 assert load(d/path)==load(d/'archive'/path)
PY
pub="$d/preflight/sealed/public.json"
private="$d/preflight/sealed/private.json"
python3 -m "$p.score_controls" "$pub" "$d/outputs/controls" "$d/outputs/selection"
cmp "$d/archive/outputs/selection/controls.json" "$d/outputs/selection/controls.json"
bash "$v/compare.sh" "$d" cells > "$d/cells.log" 2>&1 &
cells=$!
for stage in base main guided repair; do bash "$v/compare.sh" "$d" "$stage"; done
wait "$cells"
bash "$v/compare.sh" "$d" lock
python3 -m "$p.seal" "$d/preflight/sealed" "$d/trials/primary/starts.json"
cmp "$d/preflight/sealed/correction-witnesses.json" "$d/archive/preflight/sealed/correction-witnesses.json"
python3 -m "$p.score_controls" "$pub" "$d/outputs/controls" "$d/outputs/selection" "$private" "$d/outputs/control-scores.json"
python3 -m "$p.bridge" "$d" "$d/bridge.json"
cmp "$d/bridge.json" "$v/results/bridge.json"
python3 -m "$p.score" score "$d/trials" "$d/preflight/sealed" "$d/preflight/train" "$base/data/pairs.json"
wait "$job" || { tail -60 "$d/guest.log"; exit 1; }
python3 -m "$p.receipt" "$d"
git status --porcelain
test -z "$(git status --porcelain)"
