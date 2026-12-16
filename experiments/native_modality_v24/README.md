# Reflex Live · a numerical workspace

[Watch the live run](https://github.com/ilbertt/reflex/releases/download/native-modality-v24-evidence/reflex-live.mp4) · [Watch offline replay](https://github.com/ilbertt/reflex/releases/download/native-modality-v24-evidence/offline-replay.mp4) · [Findings and limitations](REPORT.md) · [Evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v24-evidence)

![Restored expense calculation](results/live.png)

## Try it offline

On a prepared emulation host with Python 3.11+ and QEMU x86-64 on PATH, run `./reflex-live` from the repository root. Press **Play recording**. A new guest disk receives the archived numerical decisions. After the cold restart, enter a date, description, signed integer amount and category. Click **Add row**. The guest recomputes the total using its installed program. No model is connected. The example uses integer units and totals every date. The automatic monthly filter failed.

On a new checkout restore the files first. The delta bundle uses the pinned v11 base. The following commands download public artifacts. They never provision a machine.

```bash
git clone --branch native-modality-v24-evidence https://github.com/ilbertt/reflex.git
cd reflex
git config core.hooksPath .githooks
python3 -m experiments.native_modality_v24.guest.assets restore .runs/v24
curl -fsSL --retry 4 https://github.com/ilbertt/reflex/releases/download/native-modality-v24-evidence/recording.json -o .runs/v24/recording.json
grep '  recording.json$' experiments/native_modality_v24/results/SHA256SUMS | (cd .runs/v24 && shasum -a 256 -c -)
./reflex-live --replay
```

By default a replay gets a new random workspace under .runs/v24. Use `./reflex-live --replay --workspace example` once for a named disk, then `./reflex-live --workspace example` to open it again. Choose **Shut down** from the machine menu to close the guest. Keep the disk file to retain your changes. No launcher mode provisions or resumes a stopped machine.

[Architecture](ARCHITECTURE.md) · [Wire format](LIVE_PROTOCOL.md) · [Numerical actions](NUMERICAL_INTERFACE.md) · [Research plan](RESEARCH_PLAN.md) · [Freefall audit](FREEFALL_ANALYSIS.md) · [Guest](guest/README.md)

## Start an interactive session

For a remote guest, prepare an existing authorized Boat machine at /home/user/reflex and put its verified ELF under .runs/v24. Set BOAT_CLI to the installed Boat CLI path if absent from PATH. On the Mac, set REFLEX_BOAT to the running sandbox ID. The launcher controls disconnected QEMU over a private forward and opens a local browser. Unset REFLEX_BOAT for a local interactive demo. Run terminal sessions under tmux.

```bash
./reflex-live --workspace personal
./reflex-live --workspace personal --model-port 8241
./reflex-live --workspace personal --model-port 8241 --voice-model "$HOME/Models/vosk-en"
./reflex-live --private-five --workspace private24 --model-port 8241
./reflex-live --replay /absolute/path/to/recording.json
```

Choose one mode at a time. Offline mode can append data and run installed functions. Online mode requires an independently authorized, SSH-forwarded server. Choose a new workspace name to create a blank 4 MiB guest disk. Reuse a name to reopen it. Boat deletion destroys unexported workspaces. Save the raw disk privately after shutdown before deleting a sandbox. Never attach a physical disk. The five-request mode keeps a local private log on clean shutdown. Do not publish that log. With model access enabled, submitted requests and the scoped machine description including names and displayed result go to the server.

For voice install vosk 0.3.45 into the Mac interpreter and provide a local English model directory. Hold the microphone button to speak, release, review the transcript and submit. No browser cloud speech recognition is used. Do not expose the HTTP listener outside loopback. Select fields in the column headers and point at a position on the result strip. The active preview has no durable authority. Confirm to save, or press Escape to discard. Disconnect leaves the installed function active. Use the machine menu to undo, cold restart or shut down. The local browser status is distinct from model decision and machine execution time.

On the designated Boat emulation host, replace the Boat argument with `--image /absolute/path/to/reflex-v24.elf --workspace /absolute/path/to/test.raw --no-open` and unset REFLEX_BOAT. For browser tests use the local URL printed by the server.

## Prepare the guest on Boat

Use an authorized sandbox with included credits. Copy the candidate source to /home/user/reflex without credentials. From the repository root run

```bash
v=experiments/native_modality_v24
bash "$v/boat.sh" /home/user/build24
mkdir -p .runs/v24
cp /home/user/build24/guest/reflex-v24.elf .runs/v24/
```

The script restores earlier boot prerequisites by digest and runs checks using CPU torch, QEMU, the actual guest and a C harness for the exact lowering. The v23 controller on v24 serves as the legacy regression. It cannot provide equivalent application or graphical actions. The panel branch remains separated from the controller checkout until integration.

## Prepare scoring on RunPod

First confirm cost, available balance and approval. Use the official RunPod integration to create a single Secure Cloud GPU with SSH, temporary storage only, and an explicit stop deadline. A 48 GB A40 can be used to try one of the pinned 7B and 14B coding models at a time in bf16. Use a clean training-free checkout containing the provider and service without the panel. Install the GPU image's PyTorch and use Python 3.11. Generate a fresh random secret of at least 32 characters for REFLEX_LIVE_KEY. Supply the same value privately at the service and client. Keep it out of command history, commits, screenshots, logs and recordings.

```bash
bash experiments/native_modality_v24/runpod.sh 14b
```

Wait for the local server's model and cache diagnostic. Use the direct SSH host and port returned by RunPod with your registered key and `ssh -N -L 127.0.0.1:8241:127.0.0.1:8241 -p PORT root@HOST`. Never expose the scoring port on the public Internet. For Boat experiments use a private reverse forward to the Mac tunnel via `boat forward --reverse --local 8241 --remote 8241 BOX_ID`. Close both forwards when finished. Verify the research artifacts and delete the pod through the official integration. Use the same private secret at the service and client. For example, generate it locally with `openssl rand -hex 32` and provide it as REFLEX_LIVE_KEY through private session configuration. Never include it in a report or recording.

[Qwen2.5-Coder 7B](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) and [14B](https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct) are Apache-2.0 models with existing coding competence and direct PyTorch access to next-token scores. Pinned revisions are in service.py. These two sizes allow the same decision interface and model family across price-performance tests. The larger model requires roughly 28 GB for bf16 weights before runtime and cache overhead. Only the selected letter-column logits are used, with temperature-free argmax. No training or text program generation is required.

## Trials

Run from the full evaluation checkout on Boat, using a distinct output directory for each run. First freeze the panel hash, run the development-only pilot with each available model and select from development results only. The scorer host receives no hidden rows or future clarifications.

```bash
p=experiments.native_modality_v24
v=experiments/native_modality_v24
elf=/home/user/build24/guest/reflex-v24.elf
python3 -m "$p.evaluate" "$elf" /home/user/dev7 --panel "$v/development.json"
python3 -m "$p.evaluate" "$elf" /home/user/numerical
python3 -m "$p.evaluate" "$elf" /home/user/relabel --relabel
python3 -m "$p.evaluate" "$elf" /home/user/disabled --disabled
bash "$v/voice.sh" /home/user/voice24
"$TORCH_PYTHON" -m "$p.evaluate" "$elf" /home/user/demo --panel "$v/demo.json" --voice-model "$VOSK_MODEL" --speech-wav /home/user/voice24/voice.wav
"$TORCH_PYTHON" -m "$p.evaluate" "$elf" /home/user/ledger --panel "$v/ledger.json" --voice-model "$VOSK_MODEL" --speech-wav /home/user/voice24/voice.wav
python3 -m "$p.replay" export "$v/ledger.json" /home/user/ledger /home/user/recording.json
```

The evaluation uses a fixed December 2026 calendar and synthetic speech for a selected-column request. The speech fixture used the local Vosk small en-us 0.15 model, archive SHA-256 `30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498`. The unfiltered ledger and the unsuccessful monthly request are separate trials. The 7B and 14B first trials used the original controller at d224605. The updated development comparisons used the code locked at e2140a9. For the fresh GPU repeat a new service and evaluation tree were staged from that commit with the same pinned weights. The model service received only provider.py and service.py. The independent panel was available only to the evaluator.

## Full replay from the public tag

On a fresh authorized Boat sandbox with uv and the standard build environment, run `bash experiments/native_modality_v24/reproduce.sh /home/user/final24`. Use a new absolute destination. This replays earlier prerequisites, builds the ELF and UEFI media, verifies digests and numerical records, re-executes applications on disposable disks and checks recovery. The optional REFLEX_V24_PREREQ is a prepared root containing verified base/run and base/source and v20 through v23 student archives, with TORCH_PYTHON and QEMU_ROM set. REFLEX_V24_CACHE may contain a local mirror of the release. All files are digest checked in either mode.

The [verification receipt](https://github.com/ilbertt/reflex/releases/download/native-modality-v24-evidence/clean-checkout-verification.json) is separate from the source commit. The live24 archive includes attempted choices and rejections, approved mutations, clocked observations, outcomes and the independent repeat. The two MP4 files show live and recorded runs respectively. The live video includes the synthetic utterance mixed at its microphone interval. The workspaces24 archive contains three small guest disks. Copy a disk to a private location before opening it with `--workspace /absolute/path/to/copy.raw`. recovery24 preserves the regression evidence. The two boot images restore from the image bundle.
