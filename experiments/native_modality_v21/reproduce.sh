#!/usr/bin/env bash
# On Boat. Fresh checkout, CPU torch environment, verified v19 scratch directory.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${QEMU_ROM:?OVMF directory}" "${TORCH_PYTHON:?absolute CPU torch interpreter}"
d=${1:?new absolute output directory}
base=${2:?verified v19 replay directory}
old=${3:?matching v19 checkout}
[[ "$d" == /* && "$base" == /* && "$old" == /* && ! -e "$d" ]]
p=experiments.native_modality_v21
v=experiments/native_modality_v21
mkdir -p "$d"/{downloads,original,pilot,v20}
for n in 10 11; do
  dir=experiments/native_modality_v$n
  test -d "$old/$dir/.runs"
  if [[ ! -e "$dir/.runs" ]]; then
    mkdir "$dir/.runs"
    for input in "$old/$dir/.runs/"*; do ln -s "$input" "$dir/.runs/"; done
  fi
done
python3 - "$base" <<'PY'
from pathlib import Path
from experiments.native_modality_v19.judge import read
import sys
r=read(Path(sys.argv[1])/'verification.json')
assert r['commit']=='5d272dcf84e9783f68e5777161d7a360c02c4be8'
assert r['contexts']==30 and r['recovered_media_commits']==60
PY
url=https://github.com/ilbertt/reflex/releases/download
while read -r hash file; do
  [[ "$file" =~ ^[a-zA-Z0-9._-]+$ ]]
  if [[ -n "${REFLEX_V21_CACHE:-}" ]]; then
    cp "$REFLEX_V21_CACHE/$file" "$d/downloads/"
  else
    curl -fsSL --retry 4 --proto '=https' --proto-redir '=https' "$url/native-modality-v21-evidence/$file" -o "$d/downloads/$file"
  fi
  echo "$hash  $d/downloads/$file" | sha256sum -c -
done < "$v/results/SHA256SUMS"
curl -fsSL --retry 4 --proto '=https' --proto-redir '=https' "$url/native-modality-v20-evidence/live20.tgz" -o "$d/v20/live20.tgz"
grep '  live20.tgz$' experiments/native_modality_v20/results/SHA256SUMS | (cd "$d/v20" && sha256sum -c -)
tar xzf "$d/v20/live20.tgz" --no-same-owner -C "$d/v20" model
export REFLEX_V20_STUDENT="$d/v20/model/guest.bin"
python3 -m experiments.native_modality_v19.audit "$d/downloads/"*.tgz "$d/downloads/"*.tar.gz
python3 -m "$p.guest.assets" restore "$d/downloads"
for f in experience21 live21 research21; do
  tar xzf "$d/downloads/$f.tgz" --no-same-owner -C "$d/original"
done
tar xzf "$d/downloads/gpu21.tgz" --no-same-owner -C "$d"
guest() {
  local g="$d/g21"
  bash "$v/guest/system.sh" build "$g" "$base" "$d/original/bank/wide.json" || return 1
  for file in reflex-v21.elf reflex-v21-uefi.img; do cmp "$g/$file" "$d/downloads/$file" || return 1; done
  cmp "$g/model/guest.bin" "$d/original/model/guest.bin" || return 1
  bash "$v/guest/system.sh" test "$g" "$base" || return 1
  bash "$v/guest/system.sh" live "$g" "$base" "$d/pilot/sealed/guest.json" || return 1
  cmp "$g/live21/summary.json" "$d/original/live21/summary.json" || return 1
  bash "$v/guest/system.sh" legacy "$g" "$base"
}
python3 -m "$p.seal" "$d/pilot/sealed"
cmp "$v/results/manifest.json" "$d/pilot/sealed/manifest.json"
guest > "$d/guest.log" 2>&1 &
guest_pid=$!
python3 -m unittest -v "$p.test_seal" "$p.test_judge" "$p.test_generate" "$p.guest.test_student"
"$TORCH_PYTHON" -m unittest -v "$p.test_pipeline"
python3 -m "$p.corpus" exclude "$d/pilot/sealed" "$d/pilot/blocklist.json"
python3 -m "$p.corpus" make "$d/pilot/blocklist.json" "$d/bank" 100000 2
python3 -m "$p.corpus" split "$d/bank" 4000
for f in design.json wide.json narrow.json dev.json; do cmp "$d/bank/$f" "$d/original/bank/$f"; done
python3 -m "$p.audit" "$d/bank" "$d/pilot/sealed" "$d/overlap.json"
cmp "$d/overlap.json" "$v/results/overlap.json"
python3 -m "$p.inputs" project "$d/bank" "$d/pilot/sealed/public.json" "$d/project"
(cd "$d"; grep '  project/' "$OLDPWD/$v/results/bank.sha" | sha256sum -c -)
python3 -m "$p.feedback" select "$d/bank/dev.json" "$d/development" "$d/selection.json"
cmp "$d/selection.json" "$v/results/selection.json"
python3 -m "$p.feedback" train "$d/bank/dev.json" "$d/full/wide-4000-21/development.json" "$d/development-errors"
python3 -m "$p.repair_data" "$d"
cmp "$d/more_errors/errors.json" "$d/original/more_errors/errors.json"
python3 -m "$p.feedback" public "$d/pilot/sealed/public.json" "$d/request/wide-4000-21.json" "$d/observed"
for step in baseline search lock; do bash "$v/stages.sh" "$d" "$step"; done
cmp "$d/lock.json" "$d/original/lock.json"
python3 -m "$p.generalization" "$d" "$d/generalization.json"
python3 -m "$p.diagnose" "$d" "$d/diagnostic.json"
for f in generalization.json diagnostic.json; do cmp "$d/$f" "$v/results/$f"; done
wait "$guest_pid" || { tail -60 "$d/guest.log"; exit 1; }
bash "$v/stages.sh" "$d" score
cmp "$d/scores/scores.json" "$d/original/scores/scores.json"
python3 -m "$p.receipt" "$d"
git status --porcelain
test -z "$(git status --porcelain)"
