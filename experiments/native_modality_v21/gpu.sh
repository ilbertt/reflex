#!/usr/bin/env bash
# RunPod only. Use the public source at fd50cce for the blind host experiment.
# No reference programs, private answers, probe bank or panel generator here.
set -euo pipefail
cd "$(dirname "$0")/../.."
p=experiments.native_modality_v21
stage=${1:?stage}
i=${2:?projected input directory}
o=${3:?output directory}
[[ "$i" == /* && "$o" == /* ]]
mkdir -p "$o"
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DOWNLOAD_TIMEOUT=100 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
small=(Qwen/Qwen2.5-Coder-0.5B-Instruct ea3f2471cf1b1f0db85067f1ef93848e38e88c25)
medium=(Qwen/Qwen2.5-Coder-1.5B-Instruct 2e1fd397ee46e1388853d2af2c993145b0f1098a)
large=(Qwen/Qwen2.5-Coder-7B-Instruct c03e6d358207e414f1eca0bb1891e29f1db0e242)
v20=(Qwen/Qwen2.5-0.5B-Instruct 7ae557604adf67be50417f59c2c2f167def9a775)
case "$stage" in
pilot)
  git rev-parse HEAD > "$o/commit"
  python -u -m "$p.gpu" pilot "$i/train" "$o/pilot" "${small[@]}"
  python -u -m "$p.gpu" pilot "$i/train" "$o/pilot-medium" "${medium[@]}"
  python -u -m "$p.gpu" development "$i/train" "$o/development" "${small[@]}"
  ;;
fit)
  # V21 selected plain by development execution on Boat.
  python -u -m "$p.gpu" full "$i/train" "$o/full" "${small[@]}" --primary plain
  python -u -m "$p.gpu" repeat "$i/train" "$o/midfit" "${medium[@]}" --primary plain
  ;;
repair)
  python -u -m "$p.gpu" repair "$i" "$o/repair" "${small[@]}" --head "$o/full/wide-4000-21/adapter.safetensors"
  ;;
direct)
  for q in request paraphrase; do
    python -u -m "$p.gpu" infer "$i/$q" "$o/$q" "${small[@]}" --head "$o/full" --primary wide-4000-21
  done
  python -u -m "$p.gpu" infer "$i/request" "$o/medium_native" "${medium[@]}" --head "$o/midfit" --primary repeat
  ;;
correct)
  python -u -m "$p.gpu" correct "$i/request" "$o/corrected" "${small[@]}" --head "$o/repair/adapter.safetensors"
  ;;
controls)
  python -u -m "$p.gpu" text "$i/request" "$o/text-small" "${small[@]}"
  python -u -m "$p.gpu" text "$i/request" "$o/text-medium" "${medium[@]}"
  python -u -m "$p.gpu" text "$i/request" "$o/text-large" "${large[@]}"
  python -u -m "$p.gpu" v20 "$i/request" "$o/v20" "${v20[@]}" --head "$i/high256-20.safetensors"
  ;;
repeat)
  git rev-parse HEAD > "$o/repeat_commit"
  python -u -m "$p.gpu" repeat "$i/train" "$o/refit" "${small[@]}" --primary plain
  mkdir "$o/one"
  cp -r "$o/full/wide-4000-21" "$o/one/"
  python - "$o" <<'PY'
import json,sys
from pathlib import Path
d=Path(sys.argv[1])
x=json.loads((d/'full/fits.json').read_bytes())
(d/'one/fits.json').write_text(json.dumps({'wide-4000-21':x['wide-4000-21']}))
PY
  python -u -m "$p.gpu" infer "$i/request" "$o/reload" "${small[@]}" --head "$o/one" --primary wide-4000-21
  python -u -m "$p.gpu" infer "$i/request" "$o/repeat" "${small[@]}" --head "$o/refit" --primary repeat
  ;;
*) exit 2;;
esac
