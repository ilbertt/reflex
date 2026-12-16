#!/usr/bin/env bash
# Synthetic development speech fixture on Boat. No live microphone.
set -euo pipefail
d=${1:?new absolute output directory}
[[ "$d" == /* && ! -e "$d" ]]
mkdir "$d"
espeak-ng -v en-us -s 140 -w "$d/source.wav" 'Show the total of this column.'
ffmpeg -nostdin -loglevel error -i "$d/source.wav" -ar 16000 -ac 1 -c:a pcm_s16le "$d/voice.wav"
sha256sum "$d/voice.wav"
