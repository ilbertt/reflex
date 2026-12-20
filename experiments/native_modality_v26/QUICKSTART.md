# Reflex 26 · Mac

Python 3.11+, QEMU x86 system emulator, checkout root. V26 is opt-in. The
unqualified launcher still runs v25 and `--v24` still selects v24. No command
here orders a GPU. Do not mount physical media or a v25 disk.

```bash
# When a verified bundle is present in .runs/v26, or after evidence publication:
./reflex-live --v26 setup
./reflex-live --v26 --fresh --offline
```

The verified development machine already has both images; skip setup there.
The downloader targets the separate `native-modality-v26-cpu-evidence`
checkpoint. The first restore needs the public v11 tensor
base. The Mac app verifies the full resulting ELF before opening QEMU.
Offline on a *blank* disk means empty, not an intelligence demo. Open the
displayed inspector link to see actual guest state. Choose **Shut down**.
Reopen with `./reflex-live --v26 --workspace NAME --offline`, substituting
the displayed workspace name. The owner-only directory `~/.reflex-v26`
holds separate disks and cold backups. Never share this directory.

## Live model, separately authorized

Use synthetic requests only. A scorer sees descriptions, request text and
selected state, never a disk or the grading key. Use **only** an already
authorized GPU, a private tunnel to loopback, and a fresh random shared
`REFLEX_LIVE_KEY` of at least 32 ASCII characters, delivered out of band.
Do not expose a server on a public port. Copy only `native_modality_v24/`
`provider.py` and `service.py` plus v26 `service.py`, `gs1_provider.py`,
`pilot.sh` and `benchmark.py` preserving their `experiments/` package paths.
Do not upload the panel, trial data, workspace files or Git credentials.

```bash
# GPU shell in the staged tree, no public listeners. Requires a CUDA PyTorch
# runtime for Qwen, Python >=3.11, git, pip, venv and GNU timeout.
export REFLEX_STAGE=/tmp/reflex26 REFLEX_SECONDS=900
pilot=experiments/native_modality_v26/pilot.sh
timeout -k 15 900 bash "$pilot" prepare 0.8B
bash "$pilot" benchmark 0.8B /tmp/reflex26/gs1.jsonl
bash "$pilot" serve 0.8B 8261
# Stop it before changing models on a tight GPU.
timeout -k 15 900 bash "$pilot" prepare 14b
bash "$pilot" serve 14b 8263
```

Serve commands block and expire. Run one at a time unless both fit the
approved allocation. **A process timeout does not terminate a paid pod**.
Require an independent provider-side lease, start with the pilot only,
collect logs and metrics, verify hashes, then terminate the owned pod and
check inventory and billing. Never leave a GPU up awaiting a user. The
GS1 runtime and Qwen use separate environments. Model loading, memory
headroom and wall time for joint service remain unverified. The
[A40 label pilot](GS1_ANALYSIS.md) loaded one model at a time.

On the Mac, after forwarding the corresponding ports over the authenticated
tunnel and setting the same secret:

```bash
./reflex-live --v26 --fresh --model-port 8263 --talk-port 8264
# Hybrid, only if both services are live:
./reflex-live --v26 --fresh --model-port 8261 --reason-port 8263 --talk-port 8264
```

Only confirmed drafts are saved. Point at a saved item before sending a
message to include it. **Interrupt** revokes pending work. **Disconnect**
keeps the guest running. Append a compatible row under Saved information
to exercise installed behavior; **Undo** restores the preceding generation.
For local speech, pass `--voice-model PATH` and use an interpreter with
Vosk installed. Dictation puts text into the editor; review before sending.

## Behavioral comparisons on a separately authorized Boat guest host

Use the clean public checkout, restored guest ELF and authenticated
private forwards described above. No panel or oracle goes to the scorer.
Do not run a scored arm until its service identity and readiness have
been verified independently. The host runner records port routing, not
proof of which checkpoint the other end loaded.

```bash
export REFLEX_ELF=/home/user/guest/reflex-v26.elf
runner=experiments/native_modality_v26/behavior.sh
bash "$runner" B qwen first 420 --plan
# Only with a live authorized service and REFLEX_LIVE_KEY set:
bash "$runner" B qwen first 420 --run
```

Default is plan-only. `A`, `C` and `D` accept `qwen`; `B` accepts `qwen`,
`gs1`, `objective` and `hybrid`. The last two require both providers.
GS1 defaults to 8261 and Qwen to 8263 (discussion on 8264). Override
with `REFLEX_GS1_PORT` and `REFLEX_QWEN_PORT` on the guest host.
Each invocation creates a distinct `$HOME/reflex-v26-evidence/PANEL-ARM-ATTEMPT`
directory, never `/tmp`. A process timeout packages available JSON records,
exit status, provenance and run log; a host shutdown can interrupt packaging.
Do not count missing cases as successes or rerun under the same name.
Copy each `.tgz` and `.sha256` off-host immediately. Check `sha256sum -c`
on the archive and the extracted `SHA256SUMS` before cleanup. Retain the
original on failure. Review the log for privacy before publication.

After extracting each new B archive into its own directory, compare
the recorded decisions without contacting a model:

```bash
python3 -m experiments.native_modality_v26.reactive_audit \
  qwen/records gs1/records objective/records hybrid/records
```

Provide one directory per available arm. The audit reconstructs completed
trajectories from numerical scores, including the switch to the second
provider. GS1 sends positional IDs and Qwen sends letter-token IDs. These
conventions can detect a swapped route but cannot attest model weights.
Keep the load receipts separately. Execution failures remain failures and
missing IDs are explicit. Contrasts only compare shared IDs. A restatement
is a recorded input, not a verified paraphrase: review it separately for
added strategy. This command never certifies fresh inference or guest work.

## No-GPU engineering walkthrough

Two terminals, same fresh `REFLEX_LIVE_KEY` in each. The fixture has one
fixed sequence, cannot accept arbitrary objectives and exits after ten
minutes. No live model involved.

```bash
python3 -m experiments.native_modality_v26.fixture_service --port 18267
./reflex-live --v26 --fresh --fixture --model-port 18267 --talk-port 18268
```

Ask “What is a sensor reading?”, then “Please save a reading.”, then
“Remember reading 37.” Confirm. Send “Save Triple as reading times 3, on
append.” Confirm. Send “interruption check” and interrupt. Disconnect,
add −19 manually, see −57 and undo to 111. Reconnect or shut down.
`--fixture` labels the decisions visibly; do not score this as intelligence.

## CPU scoring on Boat

Keep the laptop as a client. For a Boat CPU lab only, use the native
GS1 revision from `GS1_ANALYSIS.md` installed under `/tmp/native` (Python
3.11, CPU torch 2.9.1 and torchvision 0.24.1), the verified 0.8B data-only
snapshot in `/tmp/gs` and the restored `/tmp/reflex-v26.elf`. No GPU
provisioning. Run `bash experiments/native_modality_v26/boat_cpu.sh "$HOME/run" C`
to score C. Use `A` in separate bounded slices until 24 cases, `B` for an
independent CPU repeat, `D` for acquisition, and `live` for a guest probe.
Every invocation loads the weights on Boat, starts a loopback-only numerical
server, runs the guest client there, and closes the server. Use a fresh
directory for independent repeats. Preserve failed attempts.

For interactive use, run the following **inside an existing, time-limited
Boat sandbox** with the same model environment. Set `REFLEX_LIVE_KEY` to a
fresh shared secret on both ends through a private channel. Never commit
it or put it in a shell argument. No sandbox creation or model download
is involved here.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
timeout -k 15 720 /tmp/native/bin/python -m experiments.native_modality_v26.local \
  /tmp/gs --out "/tmp/gs1-load-$(date +%s).jsonl" --port 18271 --seconds 600
```

Once the service prints `LOCAL-READY`, on the Mac forward the private
port, then start the client in a second terminal:

```bash
boat forward "$SANDBOX_ID" --remote 18271 --local 18271 --bind 127.0.0.1
./reflex-live --v26 --fresh --model-port 18271 --review-each
```

The Mac hosts the emulated workspace, **not** the model. This numerical
service has no discussion socket. `--review-each` stops after one proposed
mutation per message, even if the request has more parts. Review its effect,
approve or discard, and send a new message to continue. It never picks the
operation, supplies operands or completes a partial request automatically.
Leave off this flag for the recurrent multi-action controller. Close the
forwarder and retire the sandbox after copying verified artifacts.

## Optional GS1-0.8B on a Mac

Only for a deliberately short local demo, not evaluation or sustained
inference. It can heat the laptop. On the prepared Mac the command is:

```bash
./reflex-live --v26 --local --fresh
```

The local model uses two CPU threads and a private ephemeral loopback port;
there is no remote account, GPU or model download. Shut down the workspace
to release model memory. Select **Disconnect** to test installed behavior
without further decisions; in-process weights remain loaded until shutdown.
This is a numerical research controller, not an ordinary conversational model.

This checkout's verified local development environment is under `.runs/v26`
(ignored). Install the pinned GS1 project in a private Python 3.11 environment
or point `PYTHONPATH` at the pinned upstream tree. The local snapshot must
contain `config.json`, tokenizer, preprocessor and template assets and the
exact safetensors file listed in `GS1_ANALYSIS.md`. No Hub code is executed.
For a reproducible snapshot use `huggingface_hub.snapshot_download` with
the repository and SHA in `GS1_ANALYSIS.md` and `allow_patterns` restricted
to `*.json`, `*.jinja`, `*.safetensors`, `LICENSE`.

For a separate process with a ten-minute lease instead:

```bash
# Terminal 1; new private key for this session, shared only with the client
export REFLEX_LIVE_KEY="$(openssl rand -hex 32)"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
.runs/v26/native/bin/python -m experiments.native_modality_v26.local \
  .runs/v26/gs1-08 --out ".runs/v26/load-$(date +%s).jsonl" --port 18271 --seconds 600
# Terminal 2, same key, after LOCAL-READY
./reflex-live --v26 --fresh --model-port 18271
```

This runs only the numerical controller. General discussion needs Qwen's
separate socket. It is not a GPU substitute for the latency comparison.
