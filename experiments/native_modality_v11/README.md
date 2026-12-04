# Reflex v11 — Self-verifying computational intelligence

Reflex boots with four empty computational slots. Ask for a computation and the guest generates competing numerical programs, executes them in isolation, and asks for an expected output on an input where they disagree. A confirmed program can run, be revised, be invalidated or be rolled back. The frozen experiment completed 17 of 36 requests. An optional extra check completed 18 and cut incorrect installations from eight to three. [Experiment report](REPORT.md) · [Measured results](results/metrics.json)

## Boot and try it

Download the [standalone ELF](https://github.com/ilbertt/reflex/releases/download/native-modality-v11-evidence/reflex-v11.elf). The 508,072,444-byte image contains the compact controller, Qwen, tokenizer, numerical heads and executable runtime. Its SHA-256 is `5042f95c6d98453d291a853d7672f9123cba3d63e9a6262ecaa5bcb9ed47067c`.

```bash
qemu-system-x86_64 -machine pc -accel tcg -cpu max -smp 1 -m 2048M \
  -kernel reflex-v11.elf -nic none -nodefaults -display none \
  -monitor none -no-reboot -serial stdio
```

At `REFLEX11 READY`, type `/echo` once for local display if needed. This example starts from an empty slot using the default policy. Send each answer after its corresponding question.

```text
At each update double the saved answer before adding the incoming x.
/answer 11
/answer 1
/confirm
/run 3 0
/after 30 4 0
/after 30 -1 0
At each update double the saved answer before adding the incoming x.
```

Wait for the first timer event before sending the second timer request. The results are **3, 10 and 19**. The repeated request reuses the confirmed object. On a fresh boot, enter `/review 1` for the extra numerical check before installation. It can change the questions and answers in a session. `/memory` shows saved constraints and versions. `/unknown` declines a question. `/correct`, `/constraint`, `/replace`, `/rollback` and `/revoke` support an existing user object. [UART protocol and physical testing guide](machine/README.md)

From a checkout, replay the sealed 21-step session with a standard-library host process. The host transmits fixed user commands, verifies observations and never supplies a generated program. The guest runs disconnected. For the shorter unseen-structure example shown above, append `--script experiments/native_modality_v11/machine/structural.json`.

```bash
python3 -S -m experiments.native_modality_v11.machine.sealed \
  --image reflex-v11.elf --out /tmp/reflex11-demo.json
```

## Restore the experiment

```bash
git clone --branch experiment/native-modality-v11 --single-branch https://github.com/ilbertt/reflex.git
cd reflex
git config core.hooksPath .githooks
python3.12 -m venv .venv
.venv/bin/python -m pip install -r experiments/native_modality_v9/requirements.txt
export REFLEX_V11_PYTHON="$PWD/.venv/bin/python"
bash experiments/native_modality_v11/reproduce.sh all
```

Use the toolchain versions and environment settings in the [reproduction guide](REPRODUCTION.md). The default replay rebuilds the two images, executes the primary and review panels and boots the sealed dialogue through QEMU and OVMF. The `source` mode separately regenerates frozen model activations and all stock text proposals. The `trials` mode repeats every individually timed protected candidate comparison. All three modes use local compute.

The [evidence release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v11-evidence) contains both final boot assets, both original control images, the recording and the research archive. Its [manifest](results/artifact-manifest.json) maps 178 named research files to SHA-256 objects. The archive SHA-256 is `6eca9a369c229f8864f7e6201c631037eb8196aef262da832931b24bad0501d2`. Earlier frozen readouts are restored from the v10 release. No adapters were trained in v11. Opaque full-machine checkpoints are private and are regenerated locally during replay. [UART recording](https://github.com/ilbertt/reflex/releases/download/native-modality-v11-evidence/standalone.cast) · [Compressed UEFI medium](https://github.com/ilbertt/reflex/releases/download/native-modality-v11-evidence/reflex-v11-uefi.img.zst)
