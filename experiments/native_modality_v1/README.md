# Reflex native modality v1

A fine-tuned Qwen2.5-Coder-1.5B reads a natural-language request and predicts numerical Reflex commands autoregressively. A Rust library links those commands into an x86-64 image in process. The persistent kernel runs the image and returns frame observations. A separately trained numerical control adapter can read or change an authorized state field in the same running application.

The primary matched comparison scored 24/30 with native symbols and 25/30 with assembly on unseen combinations of familiar program components. Both scored 0/18 on the held-out reaction-game family. [Results and limitations](REPORT.md)

## Run the trained demonstration

Use a machine with Python 3.12, Rust 1.75 or later, and the dependencies in `requirements.txt`. The measured neural runs used the CUDA PyTorch container in `infra/pod.json`. The three portable adapters are included in Git. Download the pinned base model once. From this experiment directory:

```bash
bash infra/fetch.sh qwen
cargo build --release --locked --manifest-path bridge/Cargo.toml
python demo.py --backbone /tmp/reflex-v1/qwen --out .runs/my-demo
```

The demonstration generates a 16×8 pattern from a systematic test request. It checks the generated application against its independent oracle, runs two frames, asks the edit adapter to change input A from 1 to 7, and resumes in a process with no model loaded. Output includes the emitted numerical IDs, linked machine image, edit observations and framebuffer PNGs. Choose a new output directory for each run. [Recorded demonstration](results/demo/verification.json) · [Generated image before the edit](results/demo/new/frame-000001.png) · [Image after the edit](results/demo/edit/frame-000002.png)

To issue your own requests, open the terminal with a local database. By default an application grants zero editable arena bytes. The example grants the four bytes of input A. Session tickets contain local capabilities and should stay private.

```bash
mkdir -p .runs
python terminal.py --backbone /tmp/reflex-v1/qwen \
  --adapter adapters/native.safetensors --edit-adapter adapters/edit.safetensors \
  --db .runs/apps.sqlite --artifact-dir .runs/interactive \
  --a 1 --b 3 --writable-offset 0 --writable-bytes 4
```

The terminal uses the native adapter for free-form application requests. It reports generation failures. No assembly fallback is installed. Human-readable prompt processing ends at the model input. In the numerical path, Python passes integers to the linked Rust library. JSON records are diagnostics saved around the operation. [Terminal commands](TERMINAL.md) · [Wire-to-machine-code tests](NATIVE_PATH.md) · [Learned edit protocol](EDIT.md)

For the independently worded input-counter demonstration, run `python human_demo.py --backbone /tmp/reflex-v1/qwen --out .runs/my-counter`. It uses the shipped 700-step adapter, issues the request afresh, resumes the application in a new process and checks the result on 192 additional frames. [Counter verification](results/human-demo/verification.json)

## Verify the experiment

The three shipped native adapters include their fixed BF16 input and output anchors. The loader reads those tensors directly. The original and bundled exports generated identical IDs for the tile, counter and state-edit demonstrations. [Export checks](results/reproduction/exports.json)

To repeat the deterministic training comparison on a provisioned CUDA host, run `bash infra/setup.sh`, `bash infra/fetch.sh qwen`, then `tmux new-session -s reflex-det 'bash infra/deterministic_pilots.sh /tmp/reflex-det-new'` from this directory. Choose a fresh output directory. The script starts two independent 100-update runs per arm and compares their training traces, parameters, generated IDs and execution outcomes. [Deterministic comparison](results/reproduction/deterministic-comparison.json)

From the experiment directory, run the replay in tmux:

```bash
tmux new-session -s reflex-v1-replay ./reproduce.sh
```

The script builds the trusted Rust libraries, runs tests, reconstructs the verified corpus, and re-executes saved model outputs against independent checks. It uses a fresh directory under `.cache/`. Set `REFLEX_V1_PYTHON` to an existing Python environment containing the requirements if desired. Neural training and the replay of saved command streams have separate entry points.

To repeat the neural experiment, provision one GPU using the official RunPod connector, check the current price, and copy this repository to the Pod. In the specified PyTorch image use `tmux new-session -s reflex-v1-train './reproduce.sh --train'`. It creates a separate training directory and prints its path. New training runs consume GPU time. The Linux setup uses the ephemeral container disk for the environments, model cache and optimizer checkpoints. Copy outputs before terminating the Pod. The successful experiment configuration is recorded in [pod.json](infra/pod.json).

The original applications are 160×120 one-frame x86 programs. Corpus evaluation uses the fixed frame ABI and bounded Unicorn CPU. The developer terminal runs the existing transactional kernel with its isolated worker. The recorded prompt-to-executable measurements include GPU generation and CPU construction. They do not measure native application throughput.

## Files

| Artifact | Contents |
|---|---|
| [Model specification](MODEL.md) | Pretrained backbone, numerical row ranges, input/output anchors, LoRA, generation and portable checkpoint format |
| [Application corpus](dataset/README.md) | Verified programs, independent behavioral oracles, split groups, train-only expansion, and alternate descriptions |
| [Metrics](results/metrics.json) | Numerators and denominators, paired outcomes, measured costs and timings |
| [Generation records](results/) | Per-attempt outputs including failures, execution observations, training curves and feedback |
| [Trained adapters](adapters/) | Assembly, numerical program generation and numerical state editing |
| [Checkpoint inventory](results/checkpoints.json) | Digests and sizes of complete resumable training checkpoints |
| [Infrastructure](results/infrastructure.json) | GPU, image, lifetime, budget and teardown status |

All large base weights are fetched from the authors' repositories by revision. Both public base models declare Apache-2.0. The v0 assembler and guest artifacts retain their upstream MIT notice. [Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/tree/2e1fd397ee46e1388853d2af2c993145b0f1098a) · [Zero-App checkpoint](https://huggingface.co/alesha-pro/I-Deleted-Linux-ZeroApp-2B/tree/e3dd18c9f97bda59264b8b9010fb4e5d3d2e6ede)
