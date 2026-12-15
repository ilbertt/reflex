# Reflex v20 · Execution-guided structural program discovery

[Report](REPORT.md) · [Preregistration](ARCHITECTURE.md) · [Host results](results/metrics.json) · [Guest](guest/README.md) · [Downloads](https://github.com/ilbertt/reflex/releases/tag/native-modality-v20-evidence)

## Try a frozen demonstration

On an emulation host, restore the verified boot media and use an empty disposable workspace. No physical device is needed.

```bash
python3 -m experiments.native_modality_v20.guest.assets restore .runs/v20
python3 -m reflex.workspace .runs/v20/reflex-v20.elf .runs/v20/mine.raw --new
```

Use the [guest protocol](guest/README.md). The following is the actual guarded index request. Its three replies sum the zero-based indices of positive entries before the first zero. On the first example the positive entries are at indices zero and two. The other examples give zero and one.

```text
/pause
/table 0 1 1 4
/row 0 6 13 1
/row 0 -2 14 0
/row 0 4 15 1
/row 0 0 16 0
/row 0 3 17 0
/seek20 0 0 0 1 2 5 0 -2 1 1 Stop at the first zero. Add the zero-based indices of strictly positive values before it.
/admit 2
/persist
```

Restart without `--new`. Inspect with `/object 0` and add a row with `/row 0 9 19 0`, then `/batch 1`. The original zero still ends the scan. Correctness on three probes is insufficient for untrusted deployment.

Watch the [running totals](https://github.com/ilbertt/reflex/releases/download/native-modality-v20-evidence/neural-1.mp4), [nested guard](https://github.com/ilbertt/reflex/releases/download/native-modality-v20-evidence/neural-2.mp4) and [stateful square](https://github.com/ilbertt/reflex/releases/download/native-modality-v20-evidence/neural-3.mp4). Videos neural-0 through neural-5 and unguided-0 through unguided-5 preserve both complete panels. Files use six captured frames per second. Trial timing comes from the machine receipts.

## Independent Boat replay

Use the [v19 prerequisites](../native_modality_v19/README.md) with Python 3.11+, system NumPy, CPU torch interpreter, curl, Git, clang, lld, LLVM, mtools, x86 QEMU, OVMF, C compiler and ample scratch space. Use fresh absolute output paths. The predecessor command restores the public evidence at the pinned v19 commit. A recent verified run from that command can be reused with its matching checkout and inputs. Leave assertions enabled.

```bash
git clone --branch native-modality-v20-evidence https://github.com/ilbertt/reflex.git replay20
cd replay20
git config core.hooksPath .githooks
export QEMU_ROM=/home/user/rom TORCH_PYTHON=/home/user/env/bin/python
v=experiments/native_modality_v20
tmux new-session -d -s predecessor "bash $v/baseline.sh /home/user/v19 > /home/user/v19.log 2>&1"
tmux capture-pane -pt predecessor
# After the predecessor receipt has passed
tmux new-session -d -s checks "bash $v/reproduce.sh /home/user/check20 /home/user/v19/run /home/user/v19/source > /home/user/check20.log 2>&1"
tmux capture-pane -pt checks
```

The [runner](reproduce.sh) checks [digests](results/SHA256SUMS), rebuilds the sealed corpus and witnesses, validates all region assignments, regenerates search decisions for all 27 arms, independently checks 80,880 attempts, rescores archived text and neural outputs, repeats guest training and live inference and checks storage, interruption, rollback, protection and concurrency. The machine-readable result is verification.json. The [publication receipt](https://github.com/ilbertt/reflex/releases/download/native-modality-v20-evidence/clean-checkout-verification.json) stays outside the commit. The optional REFLEX_V20_CACHE directory substitutes local files verified by the same digests.

* research20.tgz contains the steward data, search traces, selection locks, initial and reworded development episodes, metrics and bridge checks. Treat this as retrospective evidence. A public panel cannot be reused as a blind benchmark.
* models20.tgz contains the rank heads, replacement model, raw GPU outputs, fresh reload and repeat, with public model revisions in diagnostic.py. The triple of calibration and final controls includes 0.5B, 7B and 14B. Adapted text uses the v19 small LoRA.
* live20.tgz contains the guest model, all disks, interruption trials, frames and transcripts. recovery20.tgz preserves the compatibility checks. The delta boot archive restores on top of the verified v11 base.

## RunPod regeneration

Use a separate source checkout containing no seal, guest requests, answers or evaluation artifacts. The original host runs used public main at 10fce2b plus the ranker published at bc6704b. Transfer only the training and public projection produced by prepare.py inputs on Boat. Never transfer the archive. Use PyTorch 2.4.1 CUDA 12.4, transformers 4.51.3, accelerate 1.6.0, huggingface-hub 0.36.2 and safetensors. Set HF_HUB_DISABLE_XET=1. Use trusted pinned weights. With i and o set to absolute input and output directories, run the following separately in tmux.

```bash
p=experiments.native_modality_v20
for split in calibration public; do
  for model in small coder strong; do
    python -m "$p.diagnostic" "$i" "$o/$split" "$model" "$split"
  done
done
python -m "$p.rank" "$i" "$o/fit" pilot
python -m "$p.rank" "$i" "$o/fit" full
python -m "$p.rank" "$i" "$o/fresh" fresh "$o/fit"
```

The fresh command reloads the preselected adapter and repeats one fit. For correction, generate paraphrases with reword.py on Boat, then use the same head on those public prompts with the [development runner](development.py) on RunPod. On Boat run prepare.py repairs with the alternate development directory, that prediction file and a new directory. Send only training.json, paraphrases.json and observations.json from the main stage of compare.sh to the auxiliary directory on RunPod. Use `python -m "$p.rank" "$i" "$o/fit" repair "$aux"`. Score only on Boat. The GPU repeat uses the same device, weights and seed. It cannot establish cross-hardware reproducibility.
