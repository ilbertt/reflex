#!/usr/bin/env bash
# Boat. Restore evidence and regenerate the measurements.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=${1:?new absolute output directory}
src=$d/original
base=${2:?verified v19 replay directory}
old=${3:?matching v19 source checkout}
[[ "$d" == /* && "$src" == /* && "$base" == /* && "$old" == /* && ! -e "$d" ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${QEMU_ROM:?OVMF directory}" "${TORCH_PYTHON:?absolute CPU torch interpreter}"
v=experiments/native_modality_v23
p=experiments.native_modality_v23
mkdir -p "$src" "$d/downloads" "$src/guest23"
url=https://github.com/ilbertt/reflex/releases/download/native-modality-v23-evidence
while read -r hash file; do
  [[ "$file" =~ ^[a-zA-Z0-9._-]+$ ]]
  if [[ -n "${REFLEX_V23_CACHE:-}" ]]; then
    cp "$REFLEX_V23_CACHE/$file" "$d/downloads/"
  else
    curl -fsSL --retry 4 --proto '=https' --proto-redir '=https' "$url/$file" -o "$d/downloads/$file"
  fi
  echo "$hash  $d/downloads/$file" | sha256sum -c -
done < "$v/results/SHA256SUMS"
python3 -m experiments.native_modality_v19.audit "$d/downloads/"*.tgz "$d/downloads/"*.tar.gz
for f in experience23 recovery23 research23 predictions23 models23; do
  tar xzf "$d/downloads/$f.tgz" --no-same-owner -C "$src"
done
tar xzf "$d/downloads/live23.tgz" --no-same-owner -C "$src/guest23"
for stage in direct translation guided; do
  (cd "$src/gen" && sha256sum -c "$stage.lock")
done
python3 - "$base" <<'PY'
from pathlib import Path
import sys,json
r=json.loads((Path(sys.argv[1])/'verification.json').read_bytes())
assert r['commit']=='5d272dcf84e9783f68e5777161d7a360c02c4be8' and r['recovered_media_commits']==60
PY
for n in 10 11; do
  dir=experiments/native_modality_v$n
  test -d "$old/$dir/.runs"
  if [[ ! -e "$dir/.runs" ]]; then
    mkdir "$dir/.runs"
    for input in "$old/$dir/.runs/"*; do ln -s "$input" "$dir/.runs/"; done
  fi
done
for n in 20 21 22; do
  file=live$n.tgz
  mkdir "$d/v$n"
  curl -fsSL --retry 4 --proto '=https' --proto-redir '=https' \
    "https://github.com/ilbertt/reflex/releases/download/native-modality-v$n-evidence/$file" -o "$d/v$n/$file"
  grep "  $file$" experiments/native_modality_v$n/results/SHA256SUMS | (cd "$d/v$n" && sha256sum -c -)
  tar xzf "$d/v$n/$file" -C "$d/v$n" --no-same-owner model
  export "REFLEX_V${n}_STUDENT=$d/v$n/model/guest.bin"
done
python3 -m "$p.guest.assets" restore "$d/downloads"
guest() {
  for stage in build test live legacy; do
    bash "$v/guest/system.sh" "$stage" "$d/guest23" "$base" || return 1
  done
}
guest >"$d/guest.log" 2>&1 &
guest_pid=$!
bash "$v/historical.sh" "$d/prior"
bash "$v/pilot.sh" "$d/data"
cmp "$d/data/manifest.sha" "$src/manifest.sha"
cmp "$d/prior/audit.json" "$src/audit.json"
python3 -m "$p.micro" prepare "$d/prior" "$d/micro"
mkdir "$d/capacity"
"$TORCH_PYTHON" -m "$p.tiny" "$d/data/lab/fit" "$d/capacity"
for stage in pilot recall select; do
  python3 -m "$p.score" "$stage" "$d/data/lab" "$src/gen" "$d/$stage.json"
  cmp "$d/$stage.json" "$src/$stage.json"
done
selected=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["choice"])' "$d/select.json")
python3 -m "$p.score" final "$d/data/lab" "$src/gen" "$d/study" "$selected"
python3 -m "$p.profile" "$d/data/lab" "$src/gen/guided/lengths.json" "$d/study/profile.json"
python3 -m "$p.breakdown" "$d/data/lab" "$src/gen" "$d/study"
python3 -m "$p.detail" "$d/data/lab" "$src/gen" "$d/study"
python3 -m "$p.factor" prepare "$d/data/lab" "$d/factor.json"
cmp "$d/factor.json" "$src/factor.json"
python3 -m "$p.factor" score "$d/data/lab" "$src/gen" "$d/study/factor.json"
"$TORCH_PYTHON" -m "$p.plots" "$d/study"
for f in decisions metrics profile failures adapters breakdown detail factor; do cmp "$d/study/$f.json" "$src/study/$f.json"; done
wait "$guest_pid" || { tail -60 "$d/guest.log"; exit 1; }
python3 -m "$p.last_boot" "$d/guest23"
cmp "$d/guest23/last.json" "$v/results/last.json"
for f in reflex-v23.elf reflex-v23-uefi.img; do cmp "$d/guest23/$f" "$d/downloads/$f"; done
for f in model/guest.bin model/train.json model/fit.json live23/summary.json; do
  cmp "$d/guest23/$f" "$src/guest23/$f"
done
test -z "$(git status --porcelain)"
python3 -m "$p.receipt" "$d" "$src"
