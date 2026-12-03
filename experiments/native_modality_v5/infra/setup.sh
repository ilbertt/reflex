#!/usr/bin/env bash
# Inside the experiment-owned PyTorch GPU image.
set -euo pipefail
envdir=${REFLEX_V5_ENV:-/tmp/reflex-v5-venv}
python3 -m venv --system-site-packages "$envdir"
"$envdir/bin/python" -m pip install -q safetensors==0.8.0 unicorn==2.1.4 pytest==9.2.0
"$envdir/bin/python" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())'
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
