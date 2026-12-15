#!/usr/bin/env bash
# Boat. Run only after all generation and checkpoint-selection decisions freeze.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=${1:?absolute path}
[[ "$d" == /* ]]
p=experiments.native_modality_v21
main=wide-4000-21
pub="$d/pilot/sealed/public.json"
case "$2" in
search)
  python3 -m "$p.search" "$pub" "$d/bank" "$d/full/$main/development.json" "$d/request/$main.json" "$d/search"
  ;;
baseline)
  python3 -m "$p.inputs" old "$pub" "$d/v20/rank.json" "$d/previous"
  ;;
lock)
  python3 -m "$p.evaluate" collect "$d/request" "$d/corrected" "$d/search" "$main" "$d/arms"
  for model in small medium large; do cp "$d/text-$model/text.json" "$d/arms/$model.json"; done
  cp "$d/medium_native/repeat.json" "$d/arms/medium_native.json"
  cp "$d/previous/v20.json" "$d/arms/v20.json"
  cp "$d/paraphrase/$main.json" "$d/arms/paraphrase.json"
  python3 -m "$p.evaluate" commit "$pub" "$d/arms" "$d/lock.json"
  ;;
score)
  python3 -m "$p.evaluate" score "$pub" "$d/pilot/sealed/private.json" "$d/bank" "$d/arms" "$d/lock.json" "$main" "$d/scores"
  mkdir "$d/study"
  python3 -m "$p.results" "$d" "$d/study"
  ;;
*) exit 2;;
esac
