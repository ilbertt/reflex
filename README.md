# Reflex

Reflex is an experimental neural computing environment for x86-64 emulation. A person describes a computation. A model in the guest emits numerical instructions, the runtime checks them, and the user confirms an example before installation. Saved programs can process new records after a reboot without running the model again.

**Develop on `main`.** [v20 findings](experiments/native_modality_v20/REPORT.md) · [Evidence and boot media](https://github.com/ilbertt/reflex/releases/tag/native-modality-v20-evidence) · [Recorded discovery](https://github.com/ilbertt/reflex/releases/download/native-modality-v20-evidence/neural-2.mp4) · [Historical tags](docs/milestones.md) · [Roadmap](PRODUCT_ROADMAP.md)

![A restored editable worker reports nine records after new input](experiments/native_modality_v19/results/restored.png)

## Boot a workspace

Use Python 3.11+, curl and graphical QEMU x86-64 on an emulation host. Give the guest 2 GiB of RAM. Use a new regular file in a trusted directory and keep physical devices disconnected.

```sh
git clone --branch main https://github.com/ilbertt/reflex.git
cd reflex
git config core.hooksPath .githooks
python3 -m experiments.native_modality_v20.guest.assets restore .runs/v20
python3 -m reflex.workspace .runs/v20/reflex-v20.elf .runs/v20/mine.raw --new
```

[Try a guarded loop](experiments/native_modality_v20/README.md) with `/seek20` or [try the earlier editable worker](experiments/native_modality_v19/README.md). The guest constructs a graph with `/new19`, stages a change with `/change19` and inspects a saved graph with `/object 0`. Use `/persist` to commit and omit `--new` to restart. The guest runs disconnected.

## How it works

| Component | Current responsibilities |
|---|---|
| [Host launcher](reflex/workspace.py) | Starts QEMU, attaches a marked regular file and displays guest output. The guest owns application logic and storage. |
| [Graphical environment](experiments/native_modality_v15/machine/DEVICES.md) | Framebuffer, keyboard, pointer, typed rows and two report panels. |
| [Numerical execution](experiments/native_modality_v16/abi/README.md) | Checked R16 control flow, callable routines, typed arrays, bounded memory and instruction budgets. The earlier compiled scalar path retains ring-3 isolation. |
| [Persistent jobs](experiments/native_modality_v16/kernel.inc) and [disk](experiments/native_modality_v18/REPORT.md#systems) | Two cooperative workers, priorities, events, cancellation, and three slots retaining two committed generations during updates. |
| [Guest decoder](experiments/native_modality_v17/guest/README.md) | A compact, independently trained model emits R16 rows and a stop signal directly from a human request. |
| [Pretrained transfer research](experiments/native_modality_v17/train/README.md) | Separate host experiments compare numerical decoders, transformer adaptation, distillation and offline textual diagnostics. |
| [Symbolic programming](experiments/native_modality_v18/GRAPH.md) | Typed values, block parameters, callable functions, graph edits and checked lowering. The [resident subset](experiments/native_modality_v19/guest/README.md) supports calls, scoped producer pointers and editable graph persistence. |
| [Structural search](reflex/regions.py) | Numerical region transactions, typed loop dependencies, guards, state and calls. The [resident search](experiments/native_modality_v20/guest/README.md) uses three public examples. |

## What remains unreliable

* **Unfamiliar programs.** The host solved 7/12 unfamiliar tasks against 8/12 for model-free search. The guest solved 3/6 and committed one wrong prerequisite. Three checks cannot prove a program correct.
* **Persistence.** The third slot protects retained generations across the tested failures. The spontaneous v17 I/O trigger is unknown. Keep independent backups. Do not mount upgraded data for writing with older guests.
* **Hardware.** Earlier synthetic controllers failed on two new protocols. Boot, protection, input and disk drivers remain trusted. Physical deployment is deferred.

## Development and research

The source still spans versioned directories. Move stable pieces into `reflex/` incrementally, preserving old commands and reproducibility. The [repository instructions](AGENTS.md) cover compute, review, publication and archival. For the earlier RV32I project, see the [original JEPA guide](docs/jepa-rv32i.md) and [model card](MODEL_CARD.md). To reproduce a historical build, use the [milestone index](docs/milestones.md).
