#!/usr/bin/env bash
# Inside an included Boat sandbox only. No Mac inference or billable creates.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export REFLEX_LIVE_KEY
REFLEX_LIVE_KEY=$(openssl rand -hex 32)
export PYTHONUNBUFFERED=1
p=experiments.native_modality_v26
py=${REFLEX_CPU_PYTHON:-/tmp/native/bin/python}
model=${REFLEX_GS1_DIR:-/tmp/gs}
elf=${REFLEX_CPU_ELF:-/tmp/reflex-v26.elf}
dest=${1:?absolute output directory}
arm=${2:?A, B, C, D, editor, linked, reuse or live}
[[ "$dest" == /* && "$dest" != / ]]
mkdir -p "$dest"
test -x "$py" && test -f "$elf" && test -f "$model/model.safetensors" || exit 1
exec timeout -k 15 920 "$py" - "$model" "$elf" "$dest" "$arm" <<'PY'
import subprocess
import sys
import threading
from pathlib import Path

from experiments.native_modality_v24.service import Server
from experiments.native_modality_v26.local import load

model, image, dest, arm = sys.argv[1:]
base = Path(dest)
prefix = "experiments.native_modality_v26."
runtime, metadata = load(Path(model))
print("Loaded Boat CPU", metadata, flush=True)
try:
    with Server(runtime, 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = str(server.server_address[1])
            if arm == "reuse":
                args = ["reuse", image, base, base/arm, port]
            elif arm in ("live","editor","linked"):
                name = "guest.live_check" if arm == "live" else "graph_probe"
                args = [name, image, base/arm, port]
                if arm == "linked":
                    args.append("--linked")
            elif arm == "B":
                args = ["evaluate", arm, base/arm, "--arm", "gs1", "--port", port]
            elif arm in ("A","C","D"):
                name = {"A":"blank_slice", "C":"resources", "D":"materialize"}[arm]
                args = [name, base/arm, "--port", port, "--image", image]
                if arm == "C":
                    args += ["--arm","gs1"]
                if arm == "A":
                    args += ["--seconds","420"]
            else:
                raise ValueError(arm)
            subprocess.run([sys.executable,"-m",prefix+args[0],*args[1:]],check=True,timeout=890)
        finally:
            server.shutdown()
            thread.join(3)
finally:
    runtime.close()
PY
