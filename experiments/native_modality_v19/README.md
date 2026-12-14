# Reflex v19 · Execution-grounded numerical programming

This is a research work in progress. [v18.1](../native_modality_v18/REPORT.md) is the last verified milestone. Its [protected release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v18.1-evidence) and the [failure record from the first v18 replay](https://github.com/ilbertt/reflex/releases/download/native-modality-v18-evidence/failed-replay.json) remain available.

[Preregistration](ARCHITECTURE.md) · [Work packages](DELEGATION.md) · [Progress](PROGRESS.md)

## Baseline gate

On an authorized Boat host, use the [v18.1 prerequisites](../native_modality_v18/README.md#independent-computational-replay) with Python 3.11+ and assertions enabled. Provide absolute paths to the CPU PyTorch environment and the OVMF ROM directory. The working directory must be the repository root. Supply an unused scratch directory.

```bash
export TORCH_PYTHON=/home/user/env/bin/python QEMU_ROM=/home/user/rom
tmux new-session -d -s reflex19-check 'bash experiments/native_modality_v19/baseline.sh /home/user/v19-baseline > /home/user/v19-baseline.log 2>&1'
tmux capture-pane -pt reflex19-check
```

The runner fetches the exact protected source into a separate checkout, downloads the checksum-pinned evidence, repeats the v18.1 tests, rebuilds both boot images, exercises the graphical guest and checks recovery on copies of the failed disk. It requires the fresh receipt to show all 15 retained-rollback cuts, 60 recovered-media commits, 30 execution contexts and the expected success and failure controls. It leaves the transcript and generated artifacts in scratch storage. Check the command status and receipt before starting any v19 learning work.

The original v18.1 receipt SHA-256 is `d62a129e21f37d8fb206472c22061cacbccbde703b968c7822b548b8e6cad670`. New timing data can change the receipt digest. Compare the pinned source, payloads, outcomes and counts. This baseline rescores historical GPU predictions. A separate fresh model pass is required for v19.
