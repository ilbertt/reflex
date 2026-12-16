#!/usr/bin/env bash
# Independent replay, Boat only. Never starts GPU infrastructure.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=${1:?new absolute path}
[[ "$d" == /* && ! -e "$d" ]]
p=experiments.native_modality_v24
v=experiments/native_modality_v24
test -s "$v/results/SHA256SUMS"
bash "$v/boat.sh" "$d"
mkdir "$d/downloads" "$d/recorded"
url=https://github.com/ilbertt/reflex/releases/download/native-modality-v24-evidence
while read -r hash file; do
  [[ "$file" =~ ^[a-zA-Z0-9._-]+$ ]]
  if [[ -n "${REFLEX_V24_CACHE:-}" ]]; then
    cp "$REFLEX_V24_CACHE/$file" "$d/downloads/"
  else
    curl -fsSL --retry 4 --proto '=https' --proto-redir '=https' "$url/$file" -o "$d/downloads/$file"
  fi
  echo "$hash  $d/downloads/$file" |sha256sum -c -
done < "$v/results/SHA256SUMS"
python3 -m experiments.native_modality_v19.audit "$d/downloads/"*.tgz "$d/downloads/"*.tar.gz
python3 -m "$p.guest.assets" restore "$d/downloads"
for f in reflex-v24.elf reflex-v24-uefi.img; do cmp "$d/guest/$f" "$d/downloads/$f"; done
tar xzf "$d/downloads/live24.tgz" --no-same-owner -C "$d/recorded"
for arm in numerical disabled relabel; do
  python3 -m "$p.replay" "$d/guest/reflex-v24.elf" "$v/panel/frozen.json" "$d/recorded/$arm" "$d/replayed-$arm"
done
test -z "$(git status --porcelain)"
git rev-parse HEAD
