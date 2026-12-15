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
p=experiments.native_modality_v22
v=experiments/native_modality_v22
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
  if [[ -n "${REFLEX_V22_CACHE:-}" ]]; then
    cp "$REFLEX_V22_CACHE/$file" "$d/downloads/"
  else
    curl -fsSL --retry 4 --proto '=https' --proto-redir '=https' "$url/native-modality-v22-evidence/$file" -o "$d/downloads/$file"
  fi
  echo "$hash  $d/downloads/$file" | sha256sum -c -
done < "$v/results/SHA256SUMS"
mkdir "$d/v21"
for n in 20 21; do
  file=live$n.tgz
  curl -fsSL --retry 4 --proto '=https' --proto-redir '=https' "$url/native-modality-v$n-evidence/$file" -o "$d/v$n/$file"
  grep "  $file$" experiments/native_modality_v$n/results/SHA256SUMS | (cd "$d/v$n" && sha256sum -c -)
  tar xzf "$d/v$n/$file" --no-same-owner -C "$d/v$n" model
done
export REFLEX_V20_STUDENT="$d/v20/model/guest.bin" REFLEX_V21_STUDENT="$d/v21/model/guest.bin"
python3 -m experiments.native_modality_v19.audit "$d/downloads/"*.tgz "$d/downloads/"*.tar.gz
python3 -m "$p.guest.assets" restore "$d/downloads"
for f in experience22 live22 research22; do
  tar xzf "$d/downloads/$f.tgz" --no-same-owner -C "$d/original"
done
for f in models22 predictions22; do
  tar xzf "$d/downloads/$f.tgz" --no-same-owner -C "$d"
done
guest() {
  local g="$d/guest22"
  bash "$v/guest/system.sh" build "$g" "$base" "$d/original/student-final.json" || return 1
  for file in reflex-v22.elf reflex-v22-uefi.img; do cmp "$g/$file" "$d/downloads/$file" || return 1; done
  cmp "$g/model/guest.bin" "$d/original/model/guest.bin" || return 1
  bash "$v/guest/system.sh" test "$g" "$base" || return 1
  bash "$v/guest/system.sh" live "$g" "$base" "$d/pilot/sealed/guest.json" || return 1
  cmp "$g/live22/summary.json" "$d/original/live22/summary.json" || return 1
  bash "$v/guest/system.sh" legacy "$g" "$base"
}
python3 -m "$p.seal" "$d/pilot/sealed"
cmp "$v/results/manifest.json" "$d/pilot/sealed/manifest.json"
guest > "$d/guest.log" 2>&1 &
guest_pid=$!
python3 -m unittest -v "$p.test_seal" "$p.test_interventions"
"$TORCH_PYTHON" -m unittest -v "$p.test_model"
curl -fsSL --retry 4 --proto '=https' --proto-redir '=https' "$url/native-modality-v21-evidence/experience21.tgz" -o "$d/pilot/experience21.tgz"
grep '  experience21.tgz$' experiments/native_modality_v21/results/SHA256SUMS | (cd "$d/pilot" && sha256sum -c -)
tar xzf "$d/pilot/experience21.tgz" -C "$d/pilot" --no-same-owner bank/experience.jsonl.gz
tar xzf "$d/pilot/experience21.tgz" -C "$d/v21" --no-same-owner bank/dev.json
python3 -m "$p.data" "$d/pilot/sealed" "$d/pilot/bank/experience.jsonl.gz" "$d/balanced"
(cd "$d/balanced"; sha256sum -c "$OLDPWD/$v/results/train.sha")
python3 -m "$p.audit" "$d/balanced" "$d/pilot/sealed" "$d/overlap.json"
python3 -m "$p.alternate" "$d/balanced/train" "$d/author"
python3 -m "$p.extend" "$d/pilot" "$d/balanced" "$d/expanded"
for n in expanded author; do
  for file in "$d/$n/"*.json; do cmp "$file" "$d/original/$n/$(basename "$file")"; done
done
python3 - "$d" <<'PY'
from pathlib import Path
import sys
from experiments.native_modality_v22.evaluate import banks
from experiments.native_modality_v19.judge import read
d=Path(sys.argv[1])
assert banks(d/'balanced')['broad']==read(d/'original/student-final.json')
PY
for trial in pilot devrep; do
  python3 -m "$p.selection" "$d/pilot/sealed/dev.json" "$d/gen/$trial" "$d/$trial-selection.json"
  cmp "$d/$trial-selection.json" "$v/results/$trial-selection.json"
done
python3 -m "$p.stages" blind "$d"
cmp "$d/study/lock.json" "$d/original/study/lock.json"
python3 -m "$p.stages" score "$d"
python3 -m "$p.additional" "$d" "$d/study/additional.json"
python3 -m "$p.provenance" "$d" "$d/study/provenance.json"
wait "$guest_pid" || { tail -60 "$d/guest.log"; exit 1; }
python3 -m "$p.summary" "$d" "$d/study"
python3 - "$d" <<'PY'
from pathlib import Path
import sys
from experiments.native_modality_v19.judge import save
from experiments.native_modality_v22.receipt import gpu
d=Path(sys.argv[1])
save(d/'study/repeat.json',gpu(d/'gen'))
PY
python3 -m "$p.receipt" "$d"
git status --porcelain
test -z "$(git status --porcelain)"
