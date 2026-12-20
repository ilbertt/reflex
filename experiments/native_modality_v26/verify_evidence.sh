#!/usr/bin/env bash
# On Boat. Keep archived evidence distinct from the newly booted guest.
set -euo pipefail
cd "$(dirname "$0")/../.."
export GIT_MASTER=1 PYTHONDONTWRITEBYTECODE=1
unset GH_TOKEN GITHUB_TOKEN REFLEX_LIVE_KEY
v=experiments/native_modality_v26
p=experiments.native_modality_v26
assets=${1:?absolute evidence directory}
out=${2:?new absolute replay directory}
[[ "$assets" == /* && "$out" == /* && ! -e "$out" && "$out" != "$PWD/"* ]]
mkdir -p "$out"
if [[ ${REFLEX_ARCHIVED_ONLY:-0} == 1 ]]; then
  flags=(--offline)
else
  [[ ! -e "$assets" ]]
  flags=()
fi
python3 -m "$p.evidence" "$assets" "${flags[@]}"
python3 -m "$p.evidence" "$assets" --gpu-pilot "${flags[@]}" | tee "$out/gpu-pilot.log"
python3 -m "$p.evidence" "$assets" --reactive "${flags[@]}" | tee "$out/reactive.log"
python3 -m "$p.scorecard" "$assets" | tee "$out/scorecard.json"
python3 -m "$p.guest.assets" restore "$assets"
elf="$assets/reflex-v26.elf"
python3 -m "$p.reuse" "$elf" "$assets" "$out/reuse"
python3 -m "$p.trace_replay" "$assets/boat-D.tgz" "$elf" "$out/literal"
python3 -m "$p.guest.guided_replay" "$elf" "$assets" "$out/guided" | tee "$out/guided.json"
if [[ -n ${FILM_PYTHON:-} ]]; then
  "$FILM_PYTHON" -m "$p.client.readback" "$elf" "$out/guided/guided.raw" "$out/screens"
fi
sha256sum "$v/results/SHA256SUMS" "$out/scorecard.json" "$out/guided.json"
echo VERIFIED-EVIDENCE
