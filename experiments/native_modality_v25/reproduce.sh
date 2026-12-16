#!/usr/bin/env bash
# Independent replay, Boat only. Never starts GPU infrastructure.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=${1:?new absolute path}
[[ "$d" == /* && ! -e "$d" ]]
p=experiments.native_modality_v25
v=experiments/native_modality_v25
test -s "$v/results/SHA256SUMS"
if [[ -z "${REFLEX_V25_PREREQ:-}" ]]; then
  bash "$v/boat.sh" "$d"
else
  # A separate Boat sandbox may prepare the immutable predecessor during evaluation.
  parent=$REFLEX_V25_PREREQ
  test -x "$TORCH_PYTHON"
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  python3 - "$parent/base/run/verification.json" <<'PY'
import sys,json
r=json.load(open(sys.argv[1]))
assert r['commit']=='5d272dcf84e9783f68e5777161d7a360c02c4be8'
assert r['contexts']==30 and r['recovered_media_commits']==60
PY
  mkdir "$d"
  python3 -m "$p.panel.judge"
  for n in 10 11; do
    dir=experiments/native_modality_v$n
    test -d "$parent/base/source/$dir/.runs"
    if [[ ! -e "$dir/.runs" ]]; then
      mkdir "$dir/.runs"
      for input in "$parent/base/source/$dir/.runs/"*; do ln -s "$input" "$dir/.runs/"; done
    fi
  done
  for n in 20 21 22 23; do
    grep "  live$n.tgz$" "experiments/native_modality_v$n/results/SHA256SUMS" | (cd "$parent/v$n"; sha256sum -c -)
    mkdir "$d/v$n"
    tar xzf "$parent/v$n/live$n.tgz" -C "$d/v$n" --no-same-owner model
    export "REFLEX_V${n}_STUDENT=$d/v$n/model/guest.bin"
  done
  for phase in build smoke reliability test live legacy pack; do
    bash "$v/guest/system.sh" "$phase" "$d/guest" "$parent/base/run"
  done
fi
mkdir "$d/downloads" "$d/recorded"
url=https://github.com/ilbertt/reflex/releases/download/native-modality-v25-evidence
while read -r hash file; do
  [[ "$file" =~ ^[a-zA-Z0-9._-]+$ ]]
  if [[ -n "${REFLEX_V25_CACHE:-}" ]]; then
    cp "$REFLEX_V25_CACHE/$file" "$d/downloads/"
  else
    curl -fsSL --retry 4 --proto '=https' --proto-redir '=https' "$url/$file" -o "$d/downloads/$file"
  fi
  echo "$hash  $d/downloads/$file" |sha256sum -c -
done < "$v/results/SHA256SUMS"
python3 -m experiments.native_modality_v19.audit "$d/downloads/"*.tgz "$d/downloads/"*.tar.gz
python3 -m "$p.guest.assets" restore "$d/downloads"
for f in reflex-v25.elf reflex-v25-uefi.img; do cmp "$d/guest/$f" "$d/downloads/$f"; done
elf="$d/guest/reflex-v25.elf"
tar xzf "$d/downloads/live25.tgz" --no-same-owner -C "$d/recorded"
mkdir "$d/examples"
tar xzf "$d/downloads/workspaces25.tgz" --no-same-owner -C "$d/examples"
python3 -m "$p.checks" "$elf"
python3 -m "$p.recording" "$d/recorded/film25" "$d/check-recording.json"
cmp "$d/check-recording.json" "$d/downloads/recording.json"
replay(){
  local arm="$1" model="$1"
  if [[ "$arm" == repeat25 ]]; then model=numerical; fi
  python3 -m "$p.evaluate" "$elf" "$d/replayed-$arm" --arm "$model" --replay "$d/recorded/$arm" > "$d/$arm.log"
  echo "Replayed $arm"
}
for pair in 'numerical repeat25' 'disabled blind' 'unscoped v24'; do
  read -r first second <<< "$pair"
  replay "$first" & pid=$!
  replay "$second"
  wait "$pid"
done
replay shuffle
python3 -m "$p.historical" replay "$elf" experiments/native_modality_v24/panel/frozen.json "$d/recorded/historical" "$d/replayed-historical"
test -z "$(git status --porcelain)"
python3 -m "$p.receipt" "$d"
