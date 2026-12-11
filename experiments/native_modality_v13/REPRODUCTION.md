# Reproduce the v13 experiment

From a clean checkout of `experiment/native-modality-v13`, run the selected phase in tmux. The default `all` reconstructs public artifacts, fits all three seeds, builds the machine, re-runs every discovery condition, executes the six memory sequences and boots the UEFI workspace. Use an empty output directory on a volume with room for multiple half-gigabyte images, the opaque emulator checkpoint, historical datasets and the textual baseline's source weights.

```bash
export REFLEX_V13_PYTHON=/absolute/path/to/venv/bin/python
export REFLEX_V13_OUTPUT=/absolute/path/to/empty-replay
tmux new-session -d -s reflex-v13 'bash experiments/native_modality_v13/reproduce.sh all'
tmux capture-pane -pt reflex-v13
tmux attach-session -t reflex-v13
```

All phases restore versioned v10, v11, v12 and v13 research manifests and verify the checksum of each item. The v13 manifest restores `.runs/evidence/{audit,guidance,study,machine}`. The boot images are reconstructed from the published v13 image envelope and the exact public v11 ELF. The raw quantized weights and vocabulary are extracted from its read-only model section and checked against the historical v10 layout. No paid infrastructure is needed. The initial fetch and the later offline guest run are separate operations.

| Phase | Public verification or live replay |
|---|---|
| `restore` | Restore evidence, direct ELF, UEFI disk, quantized model tensors and check both frozen corpus manifests. |
| `host` | Refit three seeded rankers, compare exported header bytes, training summaries and graph inventories, rerun structural and historical leakage checks, component and aliasing probes, independent symbolic/branch audits and archived transcript/function scoring. Reconstruct the archived primary metrics from the published per-task evidence. |
| `source` | Restore checksum-verified source-model files, generate the stock textual programs again, and require equality with saved samples. The original software/device combination matters for the sampling trace. |
| `build` | Compile the freestanding direct and firmware-linked guests. Compare the direct ELF and rebuilt GPT disk bytes against published images. Build and check the isolated mechanism fixture. |
| `study` | Cold boot each request, arm and budget. Run the fixed execution limit, five review settings, action/word/feedback ablations, deterministic multi-start and supplemental grammar mixture. Run the timed arms in sequence using one guest at a time. Independently re-evaluate proposals, selections and post-install CPU outputs and rerun privileged diagnostics on fresh traces. |
| `machine` | Boot the restored direct guest, inspect isolation and rollback, replay a historical numerical queue, check hard cutoffs, drive the sealed workspace, measure repeated native execution and restore a terminated QEMU session. Rerun five memory arms and a sixth independent composition control. |
| `firmware` | Boot the raw GPT disk with OVMF, supply only the sealed human serial input and check the recorded numeric outcomes. |
| `all` | Run all phases and the archived metrics assertion. |

The default output is a new `.runs/replay.*` directory. Fresh receipts, rebuilds and timing comparisons are retained there. `REFLEX_V13_OUTPUT` selects another empty directory. `REFLEX_V13_STORE` optionally points to a prior content-addressed research object store. The ordinary clean-clone path uses public release downloads. The standalone restore API also works with a standard-library-only Python invocation:

```bash
python -S -m experiments.native_modality_v11.assets --dest /tmp/reflex13-base --only reflex-v11.elf
python -S -m experiments.native_modality_v13.assets restore --base /tmp/reflex13-base/reflex-v11.elf --dest /tmp/reflex13-images
python -S -m experiments.native_modality_v13.machine.sealed --image /tmp/reflex13-images/reflex-v13.elf --script experiments/native_modality_v13/machine/sealed-records.json --out /tmp/sealed-reflex13.json
```

The execution-limited comparison requires identical numerical command/response streams, emitted numerical graph rows, clarification choices, decisions, independent scores and CPU results. It ignores measured clocks. The timed comparison preserves the same resources and reply limit and remeasures real active time. `equal-budget-replay.json` lists each original and fresh timed decision, consumed executions, active milliseconds, overrun and selection/correctness changes. A delayed indivisible inference may cross the time boundary and produce an abstention. Each record must pass the execution cap and an over-deadline transaction must not publish an executable. Historical queue replay verifies the individual scores and selected actions as well as independent functional utility under the fixed alternatives. No timing is inferred from the cost of a candidate on another machine.

The reference workstation used Python 3.12.1, NumPy 2.5.5, PyTorch 2.15.0, Transformers 5.24.1 and safetensors 0.8.0. Use the same libraries and Apple MPS for the source textual sample comparison. Numerical training uses a single BLAS thread. Install Clang, LLD, llvm-objcopy, a Z3 executable, QEMU with x86-64 system emulation and OVMF, mtools, zstd and curl. Set `REFLEX_V13_OVMF` to a directory containing `edk2-x86_64-code.fd` and `edk2-i386-vars.fd`. `REFLEX_V13_LIMINE` can point to the pinned loader already restored. Source sampling accepts `REFLEX_V13_SOURCE` and `REFLEX_V13_TORCH_DEVICE`. Fixed-work replay accepts `REFLEX_V13_JOBS=1..6` and defaults to two concurrent 768 MiB QEMU guests. The timed study uses one 768 MiB guest. The full standalone and firmware demonstrations use the machine defaults. Machine timing, calibrated counter frequency, process IDs and checkpoint bytes are measured again on each run.

The [machine checklist](machine/HARDWARE.md) covers physical test prerequisites and first boot. The public reproduction uses emulation.

The original full wall-time panel is preserved. Its separate timing-integrity receipt uses recorded file completion times, guest active ticks, host monotonic durations and dual-clock sampling. Host replay rechecks the published eligibility decisions and compares the sensitivity table. Fresh `all` runs the full wall panel in isolation, applies the same outcome-blind timing screen and repeats flagged groups if necessary. A wall-limited selection can change when a fresh cold forward crosses the deadline. The replay writes all paired changes. Execution-limited candidate streams and installations must match exactly.

Mode `strict` refits and boots the supplemental policy after excluding 14 opaque coarse-topology hashes. Mode `all` also includes this refit and its paired cold runs. The strict replay builds in an isolated source overlay, changes the exported head alone, and checks its SHA-256. It never substitutes the supplemental weights in the primary image. [Supplemental protocol](guidance/strict/PROTOCOL.md)
