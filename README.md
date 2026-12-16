# Reflex

Reflex is an experimental neural computer for x86-64 emulation. Describe a goal or point to something already in the workspace. A pretrained model chooses numerical actions. The guest owns the data, verified programs, event bindings and persistent results. Installed functions can run after the model disconnects and the machine restarts.

**Develop on main.** [Quick start](experiments/native_modality_v25/QUICKSTART.md) · [Watch Personal](https://github.com/ilbertt/reflex/releases/download/native-modality-v25-evidence/reflex-personal.mp4) · [Research](experiments/native_modality_v25/REPORT.md) · [Boot media](https://github.com/ilbertt/reflex/releases/tag/native-modality-v25-evidence) · [Milestones](docs/milestones.md) · [Roadmap](PRODUCT_ROADMAP.md)

![A selected computation after disconnection and cold boot](experiments/native_modality_v25/results/film25.png)

Run `./reflex-live setup` once on a fresh checkout. Then `./reflex-live` opens a local personal workspace. To try the recorded example choose `./reflex-live --replay`. For new decisions explicitly start paid inference with `./reflex-live gpu start`, wait for READY and open Reflex in a second terminal. Stop billing separately with `./reflex-live gpu stop`. The [guide](experiments/native_modality_v25/QUICKSTART.md) covers setup, privacy, backup and limits. Use `--v24` as the first argument with legacy Live disks.

Personal supports one six-column table, 256 records and four independent scalar functions. It completed 21 of 24 seeded synthetic sessions. The historical panel exposed one incorrect installation. Review previews, use test data and keep backups. Human validation remains open.

## Boot the earlier v23 workspace

Use Python 3.11+, curl and graphical QEMU x86-64 on an emulation host. Give the guest 2 GiB of RAM. Use a new regular file in a trusted directory and keep physical devices disconnected.

```sh
git clone --branch main https://github.com/ilbertt/reflex.git
cd reflex
git config core.hooksPath .githooks
python3 -m experiments.native_modality_v23.guest.assets restore .runs/v23
python3 -m reflex.workspace .runs/v23/reflex-v23.elf .runs/v23/mine.raw --new
```

Read the [direct programming and installation guide](experiments/native_modality_v22/README.md). [Try the earlier guarded loop](experiments/native_modality_v20/README.md) with `/seek20` or [try the earlier editable worker](experiments/native_modality_v19/README.md). The guest constructs a graph with `/new19`, stages a change with `/change19` and inspects a saved graph with `/object 0`. Use `/persist` to commit and omit `--new` to restart. The guest runs disconnected.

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

## Native programming research

[V24](experiments/native_modality_v24/REPORT.md) completed eight of twelve independent sessions using a 14B model and numerical choices. Two development applications continued responding to new data offline. Both frozen requests to install an automatic trigger failed. The machine supports a bounded table, computation and result card. The monthly expense filter remains unsolved.

[V23](experiments/native_modality_v23/REPORT.md) tests whether the model can transcribe a known computation. An elementary numerical stack translated 16/115 programs against 4/115 for a matched graph translator. It solved 0/24 independently written requests directly. The separate [scalar guest](experiments/native_modality_v23/guest/README.md) uses `/stack23` for scoped creation or replacement and restored five of eight requests with no incorrect installs. See the [replay guide](experiments/native_modality_v23/README.md).

[V22](experiments/native_modality_v22/REPORT.md) tests direct numerical embeddings in adapted coding-transformer layers. The matched 1.5B model solved 18 of 64 natural requests conventionally and zero directly through the numerical interface. The [direct-only guest](experiments/native_modality_v22/guest/README.md) rejected all eight proposals. [Transfer analysis](experiments/native_modality_v22/TRANSFER_ANALYSIS.md) separates language, planning and operand choices.

[The v21 pipeline](experiments/native_modality_v21/DATASET.md) generated 100,000 verified programs across 503 control-flow shapes. Its [resident student](experiments/native_modality_v21/guest/README.md) predicts graph rows and can rank editable memory. Conventional programming diagnostics stay offline.

## What remains unreliable

* **Unfamiliar programs.** The v21 direct controller solved 0/64 independently written requests. The disconnected guest solved 0/8 with neural guidance and 2/8 with deterministic editing. Use disposable workspaces. Three checks cannot prove a program correct.
* **Persistence.** The third slot protects retained generations across the tested failures. The spontaneous v17 I/O trigger is unknown. Keep independent backups. Do not mount upgraded data for writing with older guests.
* **Hardware.** Earlier synthetic controllers failed on two new protocols. Boot, protection, input and disk drivers remain trusted. Physical deployment is deferred.

## Development and research

The source still spans versioned directories. Move stable pieces into `reflex/` incrementally, preserving old commands and reproducibility. The [repository instructions](AGENTS.md) cover compute, review, publication and archival. For the earlier RV32I project, see the [original JEPA guide](docs/jepa-rv32i.md) and [model card](MODEL_CARD.md). To reproduce a historical build, use the [milestone index](docs/milestones.md).
