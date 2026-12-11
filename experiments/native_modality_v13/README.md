# Reflex v13 — Neural-guided computational synthesis

Reflex boots into an empty numerical workspace. A learned action head scores possible next edits using the request, program structure and numerical feedback. A protected executor tries the selected program. The user can answer up to three examples and confirm a surviving computation. Confirmed objects can call one another and feed persistent record-processing cells.

The clearest gain came from the library. With the same guided search and per-request caps, the guest solved all three later composition tasks with accumulated objects and none with empty memory. See the [experiment report](REPORT.md) for the separate comparisons with deterministic search, including incorrect installations and abstentions.

## Run the standalone notebook

From a checkout of the experiment branch, restore the released image and send the fixed human dialogue below. QEMU and Python 3.11+ are sufficient for this demonstration. On first use the restorer fetches the published v11 ELF once to recover the shared pretrained tensors. Each completed v13 image is self-contained.

```bash
git clone --branch experiment/native-modality-v13 --single-branch https://github.com/ilbertt/reflex.git
cd reflex
git config core.hooksPath .githooks
v=experiments/native_modality_v13
p=experiments.native_modality_v13
python3 -S -m "$p.assets" restore --dest /tmp/reflex13 --only reflex-v13.elf
python3 -S -m "$p.machine.sealed" --image /tmp/reflex13/reflex-v13.elf \
  --script "$v/machine/sealed-records.json" --out /tmp/reflex13-demo.json
```

The 68-step demonstration acquires a product, a reducer that calls it and a filter. The operator binds data to executable slots and subscribes the cell to appends. The guest checks the supplied result, updates the aggregate from 4 to −10 on a new record, handles a changed filtering preference and rechecks dependencies after rollback. A separate checkpoint replay restores the workspace in another emulator process. Appending (−4, −3) then changes the result from −10 to 2. [Recording](https://github.com/ilbertt/reflex/releases/download/native-modality-v13-evidence/standalone.cast) · [Machine commands and receipt interpretation](machine/README.md)

To interact directly:

```bash
qemu-system-x86_64 -machine pc -accel tcg -cpu max -smp 1 -m 2048M \
  -kernel /tmp/reflex13/reflex-v13.elf -nic none -nodefaults -display none \
  -monitor none -no-reboot -serial stdio
```

At the serial console, `/echo` enables local display. `/synth 2` enables learned selection; `/synth 3` enables adaptive selection. `/ask 3` reserves a shared-assumption check, and `/memo 4` enables guided compositional memory. Enter a request, answer `QUESTION` with `/answer <integer>`, `/answer overflow`, or decline with `/unknown`. Use `/confirm` only after a `READY` receipt. Typed record pads use `/records`, `/append` and `/get`.

## Verify the experiment

Use the pinned Python modeling dependencies, QEMU, LLVM/LLD, Z3, mtools, zstd and OVMF from the [reproduction guide](REPRODUCTION.md). The full comparison launches a fresh guest for every measured transaction and runs the wall-time treatments serially. Allow time for the complete cold-inference panel.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r experiments/native_modality_v9/requirements.txt
export REFLEX_V13_PYTHON="$PWD/.venv/bin/python"
bash experiments/native_modality_v13/reproduce.sh all
```

The [evidence release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v13-evidence) contains the checksum-addressed research archive, timing and solver receipts, standalone recording, compact image bundle and exported [2,977-parameter action head](https://github.com/ilbertt/reflex/releases/download/native-modality-v13-evidence/reflex-v13-search-policy.safetensors). [Per-file evidence manifest](results/artifact-manifest.json) · [Measured results](results/metrics.json)

Omit `--only` from the restore command to reconstruct both the ELF and the complete removable UEFI disk. The direct ELF SHA-256 is `e57f08d1945401ebe99fbd633f92bc406f792e1f2ad923d7df3ed79cf1cd9f04`. The GPT disk SHA-256 is `900e573afa58a89c4895338404fcb61fb1cd7b97ae537ca5b5b3147dc785decd`. Both files were rebuilt independently. Physical x86 hardware remains untested. [Physical compatibility checklist and first-boot procedure](machine/HARDWARE.md)
