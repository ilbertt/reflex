# Reflex native computational ABI

Reflex builds and edits x86-64 applications from numerical commands. The Rust encoder accepts a saved RABI stream, resolves its block and region handles, and emits a machine image. The persistent kernel runs the image, returns structured observations and applies authorized edits between frames. Once constructed, a program can run with the model disconnected.

Five published applications and four small interactive fixtures run through this interface. A reproduction with the released Zero-App model generated two working games in six attempts. Both successful games exactly matched their upstream training examples. [Experiment report](REPORT.md)

## Play a program

From this directory, build the dependency-free encoder with Rust 1.75 or later and install the Python 3.12 dependencies. On this Mac the Rust linker works with `SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk`.

```bash
cargo build --release --locked
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python play.py artifacts/flappy_bird/program.rabi
```

The desktop viewer uses Tk. Arrow keys move, Space triggers Action, and Escape closes the viewer. Replace `flappy_bird` with `arkanoid`, `snake`, `falling_sand` or `mandelbrot`. To replay without a window, supply one hex input byte per frame. The PNG is taken from the kernel's framebuffer.

```bash
.venv/bin/python play.py artifacts/arkanoid/program.rabi --tape 0202100400010802 --png /tmp/arkanoid.png
.venv/bin/python control_demo.py artifacts/flappy_bird/program.rabi
.venv/bin/python terminal.py /tmp/reflex-session.sqlite
```

The control demonstration edits the running bird's velocity, changes its gravity block, rolls back, and checks rejection of a faulting block. A second backend loads a linked application into a diskless x86 VM. Its guest has a Ring-3 sandbox and no application assembler. The measured backend was TCG. The launcher accepts `--accelerator kvm` on x86 Linux hosts that expose KVM. [Control protocol and terminal commands](KERNEL.md) · [Binary VM backend](reference/guest/README.md)

## Reproduce the results

Install Rust, Python 3.12, curl and `qemu-system-x86_64`. From this directory run the following command and follow the tmux pane. The script runs the tests, recompiles all examples, replays the six saved model attempts, rebuilds the split manifest and compares both guest pipelines. It writes results to a fresh directory under `.cache/`.

```bash
tmux new-session -s reflex-replay ./reproduce.sh
```

The first run downloads the public tokenizer and the 115,160-byte release ELF. Supply `REFLEX_TOKENIZER`, `REFLEX_OS_ELF` and `REFLEX_PYTHON` to reuse a local cache and a Python environment containing the pinned dependencies. Replaying the saved outputs uses no GPU or model weights. [Pinned reference and rebuild instructions](reference/README.md)

### Generate fresh samples on RunPod

Use the RunPod MCP to check live capacity and one-GPU pricing. The JSON file records the successful create-Pod body used here. Pass it under `body` to the connector's create-Pod tool, record the returned ID, then copy this experiment directory to the Pod. Keep each run's outputs in a fresh directory. On the specified PyTorch image, run the following inside the Pod.

```bash
tmux new-session -s reflex-generate 'bash infra/setup.sh /workspace/reflex-generations'
```

The script verifies the pinned BF16 checkpoint and tokenizer. For the Linux replay, install the distribution's `cargo` and `qemu-system-x86` packages and run `bash infra/verify.sh /workspace/reflex-generations` in a disposable copy. The matched native-construction microbenchmark also requires NASM, a C compiler and an unprivileged user. Run `python reference/native_bench.py /path/to/llm.asm/06-zero-app-os/src --out /tmp/native.json`. Its x86 routines assemble the five pinned fixtures into ordinary data buffers.

Copy back the raw generation directory, results and dataset before deleting the experiment Pod using its recorded ID. The MCP delete-Pod action also removes its local disks. The companion shutdown script uses the RunPod v2 API and validates the expected ID and name against the account before deletion. [Pod configuration](infra/pod.json) · [Setup](infra/setup.sh) · [Shutdown](infra/shutdown.py) · [Infrastructure record](results/infrastructure.json)

For the supplemental original-OS probe, download the pinned release's `zappm/minicpm5-2b-zeroapp-v21-q8_0.zappm`. Run `python baseline/boot_model.py --elf /path/to/zero-app-os.elf --weights /path/to/model.zappm --out /tmp/boot.json`. The script records the serial output and enforces a wall-clock deadline. [Recorded Q8 boot](results/linux/q8-boot.json)

## Artifact map

| Location | Contents |
|---|---|
| [ABI specification](ABI.md) | Wire format, symbol IDs, operand widths, handles, fixups, quotas and instruction coverage |
| [Rust encoder](src/lib.rs) · [Python numerical interface](wire.py) | Text-free construction, direct model-ID dispatch and binary linking |
| [Offline converter](convert.py) | Migration of upstream uasm for testing and paired data |
| [Saved applications](artifacts/) | Source, RABI, reference and Reflex machine images, verification and screenshots. Failed generations retain source and diagnostics |
| [GPU generation records](results/generations/) | All prompts, completions, token IDs, checkpoint metadata and timings |
| [Benchmarks](results/metrics.json) · [Linux replication](results/linux/) | Per-application stage times, counts and outcomes |
| [Gameplay verification](results/mechanics.json) · [Control measurements](results/control.json) | Independent mechanics oracles, live edits and rollback |
| [Paired dataset](dataset/manifest.jsonl) · [Split audit](dataset/STATS.json) | Hash-checked paths and family/duplicate-safe splits |
| [Adaptation plan](TRAINING.md) | Embeddings, LoRA, byte and symbol targets, dynamic pointers and cost estimates |

The upstream code, trusted guest components and example sources retain Alexey Fateev's MIT notice. The released model is tagged Apache-2.0. Large checkpoint files are fetched by revision and stay outside Git. [Upstream notice](reference/LICENSE.upstream) · [Pinned model release](https://huggingface.co/alesha-pro/I-Deleted-Linux-ZeroApp-2B/tree/e3dd18c9f97bda59264b8b9010fb4e5d3d2e6ede)
