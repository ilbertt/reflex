#!/usr/bin/env bash
set -euo pipefail
umask 077
dir="$HOME/.reflex-personal"
mkdir -p "$dir"
if [[ ${1:-} == voice ]]; then
  command -v uv >/dev/null || { echo 'Install uv with brew install uv'; exit 1; }
  if [[ -d "$dir/speech" && -x "$dir/client/bin/python" ]]; then echo "Speech already prepared"; exit; fi
  if [[ ! -x "$dir/client/bin/python" ]]; then uv venv --python 3.11 "$dir/client"; fi
  vosk=0.3.45
  if [[ $(uname) == Darwin ]]; then vosk=0.3.44; fi
  uv pip install --python "$dir/client/bin/python" "vosk==$vosk"
  temp=$(mktemp -d)
  cd "$temp"
  curl -fsSL --retry 3 https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip -o voice.zip
  echo '30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498  voice.zip' | shasum -a 256 -c -
  unzip -q voice.zip
  test ! -e "$dir/speech"
  mv vosk-model-small-en-us-0.15 "$dir/speech"
  exit
fi
command -v qemu-system-x86_64 >/dev/null || { echo 'Install QEMU with brew install qemu'; exit 1; }
python3 -m experiments.native_modality_v25.guest.assets restore .runs/v25
curl -fsSL --retry 4 https://github.com/ilbertt/reflex/releases/download/native-modality-v25-evidence/recording.json -o .runs/v25/recording.json
grep '  recording.json$' experiments/native_modality_v25/results/SHA256SUMS | (cd .runs/v25; shasum -a 256 -c -)
