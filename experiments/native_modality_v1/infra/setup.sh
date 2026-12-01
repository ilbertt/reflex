#!/usr/bin/env bash
# Inside the experiment-owned PyTorch GPU Pod. Use its fast local disk.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cache=${REFLEX_V1_CACHE:-/tmp/reflex-v1}
mkdir -p "$cache"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 -m venv --system-site-packages "$cache/venv"
"$cache/venv/bin/python" -m pip install -q "transformers==5.24.1" "safetensors==0.8.0" "unicorn==2.1.4" "pytest==9.2.0" pillow
if ! command -v cargo >/dev/null; then
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cargo >/dev/null
fi
cargo build --release --locked --manifest-path "$root/../native_computational_abi/Cargo.toml"
if [[ -f "$root/bridge/Cargo.toml" ]]; then
  cargo build --release --locked --manifest-path "$root/bridge/Cargo.toml"
fi
