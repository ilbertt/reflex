# Reflex Live · candidate setup

This checkout is an unverified development candidate. The published v23 release remains the verified baseline. Use the launcher only after the Boat pilot and guest checks pass. No command in the launcher provisions a machine or resumes a stopped one.

[Architecture](ARCHITECTURE.md) · [Wire format](LIVE_PROTOCOL.md) · [Numerical actions](NUMERICAL_INTERFACE.md) · [Research plan](RESEARCH_PLAN.md) · [Freefall audit](FREEFALL_ANALYSIS.md) · [Guest](guest/README.md)

## Start an interactive session

Use Python 3.11 or newer. After preparing an existing authorized Boat machine at /home/user/reflex and placing its verified ELF under .runs/v24, set BOAT_CLI to the installed Boat CLI path if it is absent from PATH. On the Mac, in this checkout, set REFLEX_BOAT to the running sandbox ID. The launcher controls a disconnected QEMU machine on Boat and opens a local browser. All commands below run in tmux.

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
bash experiments/native_modality_v24/runpod.sh 7b
```

Wait for the local server's model and cache diagnostic. The default listener is 127.0.0.1:8241. Use SSH local forwarding to that listener with the host and port returned by RunPod. Do not expose the scoring port on the public Internet. For Boat experiments use a private reverse forward to the Mac tunnel via `boat forward --reverse --local 8241 --remote 8241 BOX_ID`. Close both forwards when finished. Deleting a GPU requires separate artifact verification and cleanup through the official integration.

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
python3 -m "$p.replay" export "$v/demo.json" /home/user/demo /home/user/recording.json
```

The demo uses a fixed December 2026 calendar in the evaluation harness and synthetic speech for one selected-column request. Replaying a calendar-dependent trial requires the same clock. A failed trial must not be relabeled as a successful recording. External files, release checksum manifests and measured claims are pending actual experiments. See PROGRESS.md before resuming.
