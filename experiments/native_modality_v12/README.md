# Reflex v12 — Active computational discovery and verified composition

Reflex boots into an empty numerical workspace. A user can ask for a computation, answer up to three examples, confirm the generated graph, and use it in a persistent notebook. The guest can retrieve separately confirmed objects and generate typed calls between them. Six of six composition workflows passed. On the separate 32-request language benchmark the combined discovery policy installed ten correct and four wrong programs. Fourteen specified requests remained unresolved. [Report](REPORT.md) · [Metrics](results/metrics.json)

## Boot and replay

From the repository root, restore the released image and run the fixed human dialogue below. This path requires Python 3.11+ and QEMU. The first download includes the ~508 MB v11 ELF. A 634,381-byte v12 bundle supplies every changed byte of the direct ELF and UEFI disk. The restorer checks SHA-256 before producing either image. Once restored, both boot independently.

```bash
git clone --branch experiment/native-modality-v12 --single-branch https://github.com/ilbertt/reflex.git
cd reflex
git config core.hooksPath .githooks
v=experiments/native_modality_v12
p=experiments.native_modality_v12
python3 -S -m "$p.assets" --dest /tmp/reflex12 --only reflex-v12.elf
python3 -S -m "$p.machine.sealed" --image /tmp/reflex12/reflex-v12.elf \
  --script "$v/machine/sealed-composition.json" --out /tmp/reflex12-notebook.json
```

The 55-step session learns multiplication and squaring, builds a caller, checks two data collections, handles a contradictory dependency change, rolls back and reuses the result. For the separate case that differed from every audited historical proposal, use `sealed-new-structure.json`. To type your own request at the terminal:

```bash
qemu-system-x86_64 -machine pc -accel tcg -cpu max -smp 1 -m 2048M \
  -kernel /tmp/reflex12/reflex-v12.elf -nic none -nodefaults -display none \
  -monitor none -no-reboot -serial stdio
```

At the prompt, `/echo` enables terminal echo. Use `/discover 5` for combined discovery and `/memo 3` for confirmed composition. Answer `QUESTION` with `/answer <integer>`, `/answer overflow`, or `/unknown`. Confirm a ready proposal using `/confirm`. Notebook data, cell binding and timers have explicit operations. [Terminal commands and hardware guide](machine/README.md) · [Session recording](https://github.com/ilbertt/reflex/releases/download/native-modality-v12-evidence/standalone.cast)

## Reproduce the research

Use the numerical dependencies pinned in the repository and the reference compiler, QEMU, mtools, Z3 and zstd versions in the [reproduction guide](REPRODUCTION.md). The full replay restores external artifacts, runs the unchanged v11 baseline and five v12 policies, checks the symbolic witnesses and notebook state recovery, rebuilds both images and boots OVMF. Source mode also regenerates all 152 stock-text proposals.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r experiments/native_modality_v9/requirements.txt
export REFLEX_V12_PYTHON="$PWD/.venv/bin/python"
bash experiments/native_modality_v12/reproduce.sh all
bash experiments/native_modality_v12/reproduce.sh source
```

The [evidence release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v12-evidence) contains a boot bundle, UART recording and 326 named research artifacts in a checksum-addressed archive. The [manifest](results/artifact-manifest.json) gives paths, sizes and digests. The evidence archive SHA-256 is `3fd0665e6b29828048528ce50a1ec148d620d56a707369bfc4c10b14803d485f`. The [boot bundle](https://github.com/ilbertt/reflex/releases/download/native-modality-v12-evidence/reflex-v12-images.tar.gz) SHA-256 is `169c1b68bcc9cbb0f1c2cc8da58d3c37e61d2dc1e42f846def9b4a67364bf861`. Use `--base /path/to/reflex-v11.elf` to reuse an existing verified download. Omit `--only` to also restore the raw and compressed removable UEFI medium. The reconstruction was tested against the independently built original files.

All trained readouts and pretrained weights come from earlier, pinned releases. V12 added synthesis, verification and memory mechanisms without training a new adapter. The whole-machine QEMU checkpoint stays in the private local archive and is recreated during verification.
