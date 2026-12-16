#!/usr/bin/env bash
# Boat only. Restore the verified research inputs for the translator audit.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=${1:?new absolute path}
[[ "$d" == /* && ! -e "$d" ]]
mkdir -p "$d/original" "$d/downloads"
p=experiments.native_modality_v23
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${TORCH_PYTHON:?absolute CPU torch interpreter}"
for f in experience22 predictions22 research22 models22; do
  file="$f.tgz"
  curl -fsSL --retry 4 --proto '=https' --proto-redir '=https' \
    "https://github.com/ilbertt/reflex/releases/download/native-modality-v22-evidence/$file" -o "$d/downloads/$file"
  grep "  $file$" experiments/native_modality_v22/results/SHA256SUMS | (cd "$d/downloads" && sha256sum -c -)
  python3 -m experiments.native_modality_v19.audit "$d/downloads/$file"
  dest="$d"
  if [[ "$f" == experience22 || "$f" == research22 ]]; then dest="$d/original"; fi
  tar xzf "$d/downloads/$file" --no-same-owner -C "$dest"
done
"$TORCH_PYTHON" -m "$p.v22_audit" "$d" "$d/audit.json"
python3 - "$d" <<'PY'
from pathlib import Path
import sys
from experiments.native_modality_v19.judge import read,save
d=Path(sys.argv[1])
b=d/'original/balanced'
rows={r['id']:r for r in read(b/'train/records.json')}
save(d/'fit22.json',[dict(source=rows[k]['source']) for k in read(b/'train/broad.json')[:4000]])
save(d/'privileged.json',read(b/'privileged.json'))
PY
