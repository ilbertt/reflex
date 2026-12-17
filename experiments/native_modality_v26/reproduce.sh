#!/usr/bin/env bash
# On Boat, from a clean public checkout. No GPU provisioning or model lookup.
set -euo pipefail
cd "$(dirname "$0")/../.."
v=experiments/native_modality_v26
p=experiments.native_modality_v26
d=${1:?new absolute directory outside the source tree}
[[ "$d" == /* && ! -e "$d" && "$d" != "$PWD/"* ]]
export GIT_MASTER=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0
unset GH_TOKEN GITHUB_TOKEN REFLEX_LIVE_KEY
test -z "$(git status --porcelain)"
mkdir -p "$d/guest" "$d/control"
python3 -m "$p.panel.check"
python3 -m unittest -v "$p.test_events" "$p.test_gs1" "$p.test_session"
if [[ ${REFLEX_V26_RESTORE_ONLY:-0} == 1 ]]; then
  if [[ -n ${REFLEX_V26_CACHE:-} ]]; then
    cp "$REFLEX_V26_CACHE/reflex-v26-images.tar.gz" "$d/guest/"
  fi
  python3 -m "$p.guest.assets" restore "$d/guest"
else
  : "${TORCH_PYTHON:?v19 CPU Python required}" "${QEMU_ROM:?OVMF ROM directory required}"
  bash experiments/native_modality_v20/baseline.sh "$d/base"
  for stage in core build regress; do
    bash "$v/guest/system.sh" "$stage" "$d/guest" "$d/base"
  done
  python3 -m "$p.guest.assets" pack "$d/guest"
  cmp "$v/results/images.json" "$d/guest/images.json"
fi
elf="$d/guest/reflex-v26.elf"
python3 -m "$p.guest.check" "$elf" "$d/check"
python3 -m "$p.guest.cycle_check" "$elf" "$d/cycle"
python3 -m "$p.guest.session_check" "$elf" "$d/session"
python3 -m "$p.guest.materialize_check" "$elf" "$d/materialize"
python3 -m "$p.guest.editor_check" "$elf" "$d/editor"
for pair in A-disabled B-disabled B-first B-random; do
  python3 -m "$p.evaluate" "${pair%-*}" "$d/control/$pair" --arm "${pair#*-}" --image "$elf"
  python3 -m "$p.evaluate" "${pair%-*}" "$d/control/$pair" --score | tee "$d/control/$pair.json"
done
for arm in fifo priority edf adaptive; do
  python3 -m "$p.resources" "$d/control/$arm" --arm "$arm" --image "$elf"
done
if [[ -n ${FILM_PYTHON:-} ]]; then
  "$FILM_PYTHON" -m "$p.client.record" "$elf" "$d/film"
fi
python3 -m "$p.receipt" "$d" "$(git rev-parse HEAD)"
test -z "$(git status --porcelain)"
