#!/usr/bin/env bash
# Boat. Receives only public rows, rank outputs and train memory.
set -euo pipefail
p=experiments.native_modality_v20
d=${1:?working directory}
s=${2:?stage}
q="$d/in20/public.json"
out="$d/trials"
mkdir -p "$out"
case "$s" in
base)
  python3 -m "$p.trial" "$q" "$out/base" simple random feedback frontier retrieve compose --memory "$d/in20/high.json"
  ;;
main)
  python3 -m "$p.trial" "$q" "$out/primary" neural --predictions "$d/fit/high256-20.json"
  python3 - "$out/primary" "$d/observations.json" <<'PY'
from pathlib import Path
import sys
from experiments.native_modality_v19.judge import read,save
rows=read(Path(sys.argv[1])/'neural.json')
save(Path(sys.argv[2]),{k:dict(start=r['attempts'][0]['v'],obs=r['attempts'][0]['obs']) for k,r in rows.items()})
PY
  ;;
guided)
  python3 -m "$p.trial" "$q" "$out/primary" neural_feedback proposal --predictions "$d/fit/high256-20.json"
  python3 -m "$p.trial" "$q" "$out/primary" local replace_free --starts "$out/primary/starts.json"
  ;;
cells)
  for cell in "$d"/fit/{high64,low64,high256,low256,scratch256}-{20,30,40}.json; do
    tag=$(basename "$cell" .json)
    [[ "$tag" == high256-20 ]] && continue
    python3 -m "$p.trial" "$q" "$out/$tag" neural_feedback --predictions "$cell"
  done
  ;;
repair)
  python3 -m "$p.trial" "$q" "$out/primary" replace replace_feedback --starts "$out/primary/starts.json" --predictions "$d/fit/repair.json"
  ;;
lock)
  python3 -m "$p.score" lock "$out" base primary high64-{20,30,40} low64-{20,30,40} high256-{30,40} low256-{20,30,40} scratch256-{20,30,40}
  ;;
*) exit 2;;
esac
