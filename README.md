# Reflex

Reflex is an experimental neural computing environment for x86-64 emulation. A person describes a computation. A model in the guest emits numerical instructions, the runtime checks them, and the user confirms an example before installation. Saved programs can process new records after a reboot without running the model again.

**Develop on `main`.** The current milestone is [v17](experiments/native_modality_v17/REPORT.md). [Download the boot media](https://github.com/ilbertt/reflex/releases/tag/native-modality-v17-evidence) · [Watch the workspace](https://github.com/ilbertt/reflex/releases/download/native-modality-v17-evidence/illustration.mp4) · [Browse historical tags and releases](docs/milestones.md) · [Roadmap](PRODUCT_ROADMAP.md)

![The maximum worker displays 81 in the bottom status strip after disk recovery and a new row](experiments/native_modality_v17/results/illustration.png)

## Boot a workspace

Use a source checkout, Python 3.11 or 3.12, a graphical QEMU system x86-64 build, and room for a 2 GiB VM. The following example uses a Linux environment with a display, curl and sha256sum. The launcher uses the Python standard library. The guest runs disconnected, with a separate 4 MiB virtual data disk. Use a new regular file in a trusted directory. Keep physical devices disconnected.

```sh
git clone --branch main https://github.com/ilbertt/reflex.git
cd reflex
git config core.hooksPath .githooks
mkdir -p .runs
url=https://github.com/ilbertt/reflex/releases/download/native-modality-v17-evidence
(
  set -e
  cd .runs
  curl -fsSLO "$url/reflex-v17.elf"
  grep '  reflex-v17.elf$' ../experiments/native_modality_v17/results/SHA256SUMS | sha256sum -c -
) && python3 -m reflex.workspace .runs/reflex-v17.elf .runs/mine.raw --new
```

Type these lines one at a time in the QEMU window. The table contains two signed integer columns and a key. The two numbers after `/program` select worker A and the first column.

```text
/table 0 1 1 4
/row 0 9 20 1
/row 0 23 17 1
/program 0 0 Find my largest measurement or zero for no data.
/admit 4
/jobs
/persist
```

The example prompt asks for the maximum of 2, −3, 4 and 0, so its answer is 4. The worker should show **23** for the actual records. If generation fails, use `/cancel`. The built-in example tests only one input. Inspect the result before saving.

Wait for `DISK16 1 G 0 57416 0` with a positive generation number G. Close QEMU and restart without `--new`.

```sh
python3 -m reflex.workspace .runs/reflex-v17.elf .runs/mine.raw
```

Enter `/row 0 29 28 0` and check for **29** in the bottom status strip. Use `/persist` again to keep that change. For the UEFI image, recorded disks, failed trials and independent replay commands see the [v17 guide](experiments/native_modality_v17/README.md).

## How it works

| Component | Current responsibilities |
|---|---|
| [Host launcher](reflex/workspace.py) | Starts QEMU, attaches a marked regular file and displays guest output. The guest owns application logic and storage. |
| [Graphical environment](experiments/native_modality_v15/machine/DEVICES.md) | Framebuffer, keyboard, pointer, typed rows and two report panels. |
| [Numerical execution](experiments/native_modality_v16/abi/README.md) | Checked R16 control flow, callable routines, typed arrays, bounded memory and instruction budgets. The earlier compiled scalar path retains ring-3 isolation. |
| [Persistent jobs](experiments/native_modality_v16/kernel.inc) and [disk](experiments/native_modality_v16/storage/README.md) | Two cooperative workers, priorities, events, cancellation, and two checksummed checkpoint generations. |
| [Guest decoder](experiments/native_modality_v17/guest/README.md) | A compact, independently trained model emits R16 rows and a stop signal directly from a human request. |
| [Pretrained transfer research](experiments/native_modality_v17/train/README.md) | Separate host experiments compare numerical decoders, transformer adaptation, distillation and offline textual diagnostics. |

## What remains unreliable

* **Unfamiliar programs.** The example above was selected after scoring. Both preregistered fresh sum-to-squares dialogues failed. No native first choice solved any of the 20 held-out requests. One sampled loop passed the panel and then failed a [signed boundary test](experiments/native_modality_v17/results/stress.json).
* **Persistence.** Saving is explicit. A v17 replay hit an I/O fault during rollback. The last committed generation survived, but the prior slot was already invalidated. The repeated crash suite passed. Keep independent backups. See the [qualified replay receipt](https://github.com/ilbertt/reflex/releases/download/native-modality-v17-evidence/clean-checkout-verification.json).
* **Hardware.** Testing is under QEMU. The [device-controller study](experiments/native_modality_v17/DEVICES.md) uses simulations. The boot, protection, input and disk drivers are trusted code. Physical deployment is deferred.

## Development and research

The source still spans versioned directories. Move stable pieces into `reflex/` incrementally, preserving old commands and reproducibility. The [repository instructions](AGENTS.md) cover compute, review, publication and archival. For the earlier RV32I project, see the [original JEPA guide](docs/jepa-rv32i.md) and [model card](MODEL_CARD.md). To reproduce a historical build, use the [milestone index](docs/milestones.md).
