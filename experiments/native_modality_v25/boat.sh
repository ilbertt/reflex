#!/usr/bin/env bash
# Run only inside an authorized Boat sandbox. Never creates one.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=${1:?new absolute path}
[[ "$d" == /* && ! -e "$d" ]]
mkdir -p "$d/rom"
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=l apt-get install -y --no-install-recommends git python3 tmux clang lld llvm curl mtools zstd ffmpeg build-essential python3-numpy qemu-system-x86 seabios ipxe-qemu ovmf espeak-ng unzip > "$d/install.log"
ln -s /usr/share/OVMF/OVMF_CODE_4M.fd "$d/rom/edk2-x86_64-code.fd"
ln -s /usr/share/OVMF/OVMF_VARS_4M.fd "$d/rom/edk2-i386-vars.fd"
uv venv --python /usr/bin/python3 "$d/env"
export TORCH_PYTHON="$d/env/bin/python" QEMU_ROM="$d/rom" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv pip install --python "$TORCH_PYTHON" --torch-backend=cpu torch==2.6.0 transformers==4.51.3 accelerate==1.6.0 'numpy<2.3' safetensors
uv pip install --python "$TORCH_PYTHON" playwright vosk==0.3.45
"$TORCH_PYTHON" -m playwright install --with-deps chromium
python3 -m experiments.native_modality_v25.panel.judge
bash experiments/native_modality_v20/baseline.sh "$d/base"
for n in 10 11; do
  dir=experiments/native_modality_v$n
  test -d "$d/base/source/$dir/.runs"
  if [[ ! -e "$dir/.runs" ]]; then
    mkdir "$dir/.runs"
    for input in "$d/base/source/$dir/.runs/"*; do ln -s "$input" "$dir/.runs/"; done
  fi
done
for n in 20 21 22 23; do
  file=live$n.tgz
  mkdir "$d/v$n"
  curl -fsSL --retry 4 --proto '=https' --proto-redir '=https' \
    "https://github.com/ilbertt/reflex/releases/download/native-modality-v$n-evidence/$file" -o "$d/v$n/$file"
  grep "  $file$" experiments/native_modality_v$n/results/SHA256SUMS | (cd "$d/v$n" && sha256sum -c -)
  tar xzf "$d/v$n/$file" -C "$d/v$n" --no-same-owner model
  export "REFLEX_V${n}_STUDENT=$d/v$n/model/guest.bin"
done
for phase in build smoke reliability test live legacy pack; do
  bash experiments/native_modality_v25/guest/system.sh "$phase" "$d/guest" "$d/base/run"
done
