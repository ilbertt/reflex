# Reflex

Reflex is an experimental neural computing environment for x86-64 emulation. A person describes a computation. A model in the guest emits numerical instructions, the runtime checks them, and the user confirms an example before installation. Saved programs can process new records after a reboot without running the model again.

**Develop on `main`.** [v19 findings](experiments/native_modality_v19/REPORT.md) · [Evidence and boot media](https://github.com/ilbertt/reflex/releases/tag/native-modality-v19-evidence) · [Recorded control](https://github.com/ilbertt/reflex/releases/download/native-modality-v19-evidence/size.mp4) · [Historical tags](docs/milestones.md) · [Roadmap](PRODUCT_ROADMAP.md)

![A restored editable worker reports nine records after new input](experiments/native_modality_v19/results/restored.png)

## Boot a workspace

Use Python 3.11+, curl and graphical QEMU x86-64 on an emulation host. Give the guest 2 GiB of RAM. Use a new regular file in a trusted directory and keep physical devices disconnected.

```sh
git clone --branch main https://github.com/ilbertt/reflex.git
cd reflex
git config core.hooksPath .githooks
python3 -m experiments.native_modality_v19.assets restore .runs/v19
python3 -m reflex.workspace .runs/v19/reflex-v19.elf .runs/v19/mine.raw --new
```

[Try the editable worker](experiments/native_modality_v19/README.md). The guest constructs a graph with `/new19`, stages a change with `/change19` and inspects a saved graph with `/object 0`. Use `/persist` to commit and omit `--new` to restart. The guest runs disconnected.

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

## What remains unreliable

* **Unfamiliar programs.** The preselected model solved 0/16 requests with unfamiliar control flow. None of six fresh guest requests passed. The working example uses training prompts. Three checks cannot prove a program correct.
* **Persistence.** The third slot protects retained generations across the tested failures. The spontaneous v17 I/O trigger is unknown. Keep independent backups. Do not mount upgraded data for writing with older guests.
* **Hardware.** Earlier synthetic controllers failed on two new protocols. Boot, protection, input and disk drivers remain trusted. Physical deployment is deferred.

## Development and research

The source still spans versioned directories. Move stable pieces into `reflex/` incrementally, preserving old commands and reproducibility. The [repository instructions](AGENTS.md) cover compute, review, publication and archival. For the earlier RV32I project, see the [original JEPA guide](docs/jepa-rv32i.md) and [model card](MODEL_CARD.md). To reproduce a historical build, use the [milestone index](docs/milestones.md).
