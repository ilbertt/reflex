# Reflex

Reflex is an experimental neural computing environment for x86-64 emulation. A person describes a computation. A model in the guest emits numerical instructions, the runtime checks them, and the user confirms an example before installation. Saved programs can process new records after a reboot without running the model again.

**Develop on `main`.** [v18 findings](experiments/native_modality_v18/REPORT.md) · [Evidence and boot media](https://github.com/ilbertt/reflex/releases/tag/native-modality-v18.1-evidence) · [Recorded control](https://github.com/ilbertt/reflex/releases/download/native-modality-v18.1-evidence/seen.mp4) · [Historical tags](docs/milestones.md) · [Roadmap](PRODUCT_ROADMAP.md)

![A restored positive-sum worker returns 13 after a new input](experiments/native_modality_v18/results/seen.png)

## Boot a workspace

Use Python 3.11+, curl and graphical QEMU x86-64 on an emulation host. Give the guest 2 GiB of RAM. Use a new regular file in a trusted directory and keep physical devices disconnected.

```sh
git clone --branch main https://github.com/ilbertt/reflex.git
cd reflex
git config core.hooksPath .githooks
python3 -m experiments.native_modality_v18.assets restore .runs/v18
python3 -m reflex.workspace .runs/v18/reflex-v18.elf .runs/v18/mine.raw --new
```

[Try the two-program dialogue](experiments/native_modality_v18/README.md). The new `/graph` command constructs a typed graph inside the guest. The earlier `/program` command still produces numerical instructions. Use `/persist` to save. Omit `--new` to restart. The guest runs disconnected.

## How it works

| Component | Current responsibilities |
|---|---|
| [Host launcher](reflex/workspace.py) | Starts QEMU, attaches a marked regular file and displays guest output. The guest owns application logic and storage. |
| [Graphical environment](experiments/native_modality_v15/machine/DEVICES.md) | Framebuffer, keyboard, pointer, typed rows and two report panels. |
| [Numerical execution](experiments/native_modality_v16/abi/README.md) | Checked R16 control flow, callable routines, typed arrays, bounded memory and instruction budgets. The earlier compiled scalar path retains ring-3 isolation. |
| [Persistent jobs](experiments/native_modality_v16/kernel.inc) and [disk](experiments/native_modality_v18/REPORT.md#systems) | Two cooperative workers, priorities, events, cancellation, and three slots retaining two committed generations during updates. |
| [Guest decoder](experiments/native_modality_v17/guest/README.md) | A compact, independently trained model emits R16 rows and a stop signal directly from a human request. |
| [Pretrained transfer research](experiments/native_modality_v17/train/README.md) | Separate host experiments compare numerical decoders, transformer adaptation, distillation and offline textual diagnostics. |

| [Symbolic programming](experiments/native_modality_v18/GRAPH.md) | Typed values, block parameters, callable functions, graph edits and checked lowering. The [resident subset](experiments/native_modality_v18/guest/README.md) handles single-function graphs. |

## What remains unreliable

* **Unfamiliar programs.** Free symbolic generation solved 0/16 fresh requests. The sequential model solved one. The guest control uses familiar prompts. Both new requests failed. One admission example cannot prove intent.
* **Persistence.** The third slot protects retained generations across the tested failures. The spontaneous v17 I/O trigger is unknown. Keep independent backups. Do not mount upgraded data for writing with older guests.
* **Hardware.** Protected synthetic controllers passed four held-out configurations of a shared protocol. Boot, protection, input and disk drivers remain trusted. Physical deployment is deferred.

## Development and research

The source still spans versioned directories. Move stable pieces into `reflex/` incrementally, preserving old commands and reproducibility. The [repository instructions](AGENTS.md) cover compute, review, publication and archival. For the earlier RV32I project, see the [original JEPA guide](docs/jepa-rv32i.md) and [model card](MODEL_CARD.md). To reproduce a historical build, use the [milestone index](docs/milestones.md).
