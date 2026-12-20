#!/usr/bin/env bash
# On the guest host, never on a scorer. One named attempt per invocation.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export GIT_MASTER=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset GH_TOKEN GITHUB_TOKEN
module=experiments.native_modality_v26
panel=${1:?A, B, C or D}
arm=${2:?qwen, gs1, objective or hybrid}
attempt=${3:?new attempt name}
seconds=${4:?wall limit in seconds}
mode=${5:---plan}
[[ $# -ge 4 && $# -le 5 && ( $mode == --run || $mode == --plan ) ]]
[[ $attempt =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$ ]]
[[ $seconds =~ ^[1-9][0-9]{0,3}$ && $seconds -le 3600 ]]
qwen=${REFLEX_QWEN_PORT:-8263}
gs1=${REFLEX_GS1_PORT:-8261}
for port in "$qwen" "$gs1"; do
  [[ $port =~ ^[1-9][0-9]{3,4}$ && $port -ge 1024 && $port -lt 65535 ]]
done
(( gs1 != qwen && gs1 != qwen+1 && gs1+1 != qwen ))
name=$panel-$arm-$attempt
case "$panel-$arm" in
  A-qwen) expected=24; args=(evaluate A records --arm qwen --port "$qwen" --image "${REFLEX_ELF:-}") ;;
  B-qwen) expected=32; args=(evaluate B records --arm qwen --port "$qwen") ;;
  B-gs1) expected=32; args=(evaluate B records --arm gs1 --port "$gs1") ;;
  B-objective) expected=32; args=(evaluate B records --arm objective --port "$gs1" --second "$((qwen+1))") ;;
  B-hybrid) expected=32; args=(evaluate B records --arm hybrid --port "$gs1" --second "$qwen") ;;
  C-qwen) expected=4; args=(resources records --arm qwen --port "$qwen" --image "${REFLEX_ELF:-}") ;;
  D-qwen) expected=6; args=(materialize records --port "$qwen" --image "${REFLEX_ELF:-}") ;;
  *) echo "Unsupported comparison" >&2; exit 2 ;;
esac
if [[ $panel != B ]]; then
  [[ ${REFLEX_ELF:-} == /* && -f $REFLEX_ELF ]]
fi
printf 'Attempt %s; %s s; %s records; command:' "$name" "$seconds" "$expected"
printf ' %q' python3 -m "$module.${args[0]}" "${args[@]:1}"
printf '\n'
[[ $mode == --run ]] || exit 0
[[ ${#REFLEX_LIVE_KEY} -ge 32 && ${#REFLEX_LIVE_KEY} -le 128 ]]
changes=$(git status --porcelain)
[[ -z $changes ]]
if [[ $panel != B ]]; then
  expected_sha=$(python3 -c 'import json; print(json.load(open("experiments/native_modality_v26/results/images.json"))["images"]["reflex-v26.elf"]["sha256"])')
  actual_sha=$(sha256sum "$REFLEX_ELF")
  [[ ${actual_sha%% *} == "$expected_sha" ]]
fi
digest=$(python3 -m "$module.panel.check")
source=$(git rev-parse HEAD)
export PYTHONPATH=$PWD
[[ $HOME == /home/* ]]
base=$HOME/reflex-v26-evidence
mkdir -p "$base"
cd -P "$base"
[[ $PWD == /home/* && $PWD != "$PYTHONPATH/"* ]]
[[ ! -e $name.tgz && ! -e $name.sha256 ]]
mkdir "$name"
cd "$name"
printf '%s\n' "source=$source" "panel_sha256=$digest" "arm=$arm" "panel=$panel" \
  "seconds=$seconds" "expected=$expected" "qwen_port=$qwen" "gs1_port=$gs1" > attempt.txt
finish() {
  result=$?
  trap - EXIT
  unset REFLEX_LIVE_KEY
  shopt -s nullglob
  files=(records/*.json)
  if (( result == 0 && ${#files[@]} != expected )); then result=3; fi
  printf 'exit=%s\nrecorded=%s\n' "$result" "${#files[@]}" >> attempt.txt
  files+=(attempt.txt run.log)
  if [[ -f summary.json ]]; then files+=(summary.json); fi
  sha256sum "${files[@]}" > SHA256SUMS
  tar -czf "../$name.tgz" SHA256SUMS "${files[@]}"
  cd ..
  sha256sum "$name.tgz" | tee "$name.sha256"
  exit "$result"
}
trap finish EXIT
timeout -k 10 "$seconds" python3 -m "$module.${args[0]}" "${args[@]:1}" 2>&1 | tee run.log
unset REFLEX_LIVE_KEY
if [[ $panel == A || $panel == B ]]; then
  python3 -m "$module.evaluate" "$panel" records --score > summary.json
fi
