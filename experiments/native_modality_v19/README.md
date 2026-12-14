# Reflex v19 · Execution-grounded numerical programming

[Findings](REPORT.md) · [Preregistration](ARCHITECTURE.md) · [Evidence and boot images](https://github.com/ilbertt/reflex/releases/tag/native-modality-v19-evidence) · [Guest protocol](guest/README.md) · [Measurements](results/metrics.json)

## Try the editable control

Use an emulation host with graphical QEMU x86-64, Python 3.11+, curl and room for the guest and media. Use a new marked virtual disk. No physical device or network is needed by the running guest.

```sh
python3 -m experiments.native_modality_v19.assets restore .runs/v19
python3 -m reflex.workspace .runs/v19/reflex-v19.elf .runs/v19/mine.raw --new
```

These **known training prompts** reproduce a small size calculation and a subsequent change to save the answer in worker state. The six integers after worker and column are three supplied result and state pairs for the [fixed inputs](guest/README.md). The guest checks them before allowing confirmation. Enter one line at a time.

```text
/table 0 1 1 4
/row 0 6 13 1
/row 0 -2 14 0
/new19 0 0 4 5 0 -2 4 1 Report the number of records.
/admit 4
/persist
```

After a successful save, restart without `--new`. Enter the following.

```text
/object 0
/change19 0 0 4 4 0 0 4 4 Save and return the input length.
/admit 4
/persist
```

Restart again, inspect `/object 0` and enter `/row 0 5 7 1`. The updated worker should display three. The [recorded control](https://github.com/ilbertt/reflex/releases/download/native-modality-v19-evidence/size.mp4) uses nine records. Never downgrade a graph disk for writing. New graphs, lowered rows and checked examples share a transaction.

## Public replay on Boat

Start with the [v18.1 prerequisites](../native_modality_v18/README.md#independent-computational-replay). Set TORCH_PYTHON to the absolute CPU PyTorch environment interpreter and QEMU_ROM to the OVMF directory. Use a fresh directory, standard system Python with NumPy and a separate scratch path.

```bash
git clone --branch native-modality-v19-evidence https://github.com/ilbertt/reflex.git replay19
cd replay19
git config core.hooksPath .githooks
tmux new-session -d -s replay19 'bash experiments/native_modality_v19/reproduce.sh /home/user/check19 > /home/user/replay19.log 2>&1'
tmux capture-pane -pt replay19
```

The [script](reproduce.sh) checks [release digests](results/SHA256SUMS), regenerates the data, interprets archived predictions, rechecks alternative layouts and the historical negative-sum loop, rebuilds both boot images, then runs the disconnected guest, storage, compatibility and historical suites. Look for verification.json in the scratch directory. GPU execution is separate. The [image bundle](results/images.json) reconstructs the full ELF and UEFI image from the digest-pinned public v11 base.

* **models.tgz** contains the original GPU adapters, numerical and text proposals, pilot, resident binary and repair trajectories. **regen.tgz** adds the matched feedback and blind regeneration trials.
* **fresh.tgz** contains separately regenerated combined and correction predictions. **refit.tgz** contains a separate selected 400-step training run. These experiments used the same GPU and cached backbone.
* **research.tgz** contains pairs, alternate layouts, exact transitions, effect targets, negative examples, device replay and detailed scores. **live.tgz** contains graphical recordings as raw frames, transcripts, installed disks, crash and tamper records. The six MP4s encode frames at six per second. The triple video includes the sixth modification attempt.
* The [receipt](https://github.com/ilbertt/reflex/releases/download/native-modality-v19-evidence/clean-checkout-verification.json) identifies the replayed commit. Timing can vary. The comparison checks stable decisions independently of timing.

## Optional independent GPU runs

Use the [learning commands](LEARN.md) on RunPod with the pinned small backbone. Transfer pairs.json, layouts.json, effects.json and machine.so built by corpus.sh on Boat. Preserve the results separately from original evidence. Fit the [guest](guest/README.md) and [correction scorer](CORRECTION.md), run [regeneration](REGENERATE.md) and use `python -m experiments.native_modality_v19.text_control /root/pairs.json /root/run/text` for the text comparators. For a selected seed-19 training repeat, use the same full-stage arguments with `--arms combined --skip-text` and a new output directory. Reloading uses `--reload` and performs no updates. Reconstruct the verified masks and numerical tapes without using any held-out answers.

## Baseline gate

On an authorized Boat host, use the [v18.1 prerequisites](../native_modality_v18/README.md#independent-computational-replay) with Python 3.11+ and assertions enabled. Provide absolute paths to the CPU PyTorch environment and the OVMF ROM directory. The working directory must be the repository root. Supply an unused scratch directory.

```bash
export TORCH_PYTHON=/home/user/env/bin/python QEMU_ROM=/home/user/rom
tmux new-session -d -s reflex19-check 'bash experiments/native_modality_v19/baseline.sh /home/user/v19-baseline > /home/user/v19-baseline.log 2>&1'
tmux capture-pane -pt reflex19-check
```

The runner fetches the exact protected source into a separate checkout, downloads the checksum-pinned evidence, repeats the v18.1 tests, rebuilds both boot images, exercises the graphical guest and checks recovery on copies of the failed disk. It requires the fresh receipt to show all 15 retained-rollback cuts, 60 recovered-media commits, 30 execution contexts and the expected success and failure controls. It leaves the transcript and generated artifacts in scratch storage. Check the command status and receipt before starting any v19 learning work.

The original v18.1 receipt SHA-256 is `d62a129e21f37d8fb206472c22061cacbccbde703b968c7822b548b8e6cad670`. New timing data can change the receipt digest. Compare the pinned source, payloads, outcomes and counts. This baseline rescores historical GPU predictions. A separate fresh model pass is required for v19.
