# Reflex Native Modality v2

The same 1.5B Qwen backbone learns either compact assembly or numerical Reflex commands for 160×120 applications. The numerical arm reads a natural-language request and feeds generated integers to the existing Rust ABI linker. A bounded worker runs the resulting x86-64 frame program independently of inference. The v2 comparison tests how training transfers operation choices to unfamiliar algorithms. [Study report](REPORT.md) · [Machine-readable measurements](results/metrics.json) · [Corpus and splits](data/README.md)

## Local verification

From this directory, activate a Python environment with the v1 dependencies, Rust and Cargo. The published run uses Python 3.12. To check all application and edit attempts from a clean checkout, run:

```bash
tmux new-session -s reflex-v2-replay 'bash reproduce.sh'
```

Set `REFLEX_V2_PYTHON` to an existing interpreter, or install dependencies in a local virtual environment with `python -m pip install -r ../native_modality_v1/requirements.txt`. The replay reconstructs the new programs and the auxiliary practice set, compares generated manifests, recomputes v1 diagnostics, re-executes saved model outputs and edits, checks exported weights and reconstructs the metrics. The fresh-generation commands below run the neural models.

## Live creation and personalization

From this directory on a CUDA host, run the following in a monitored tmux session. The fetch checks the SHA-256 of the published Qwen model. The adapter argument names an exported file in `adapters/`. Substitute the filename from the study report.

```bash
bash ../native_modality_v1/infra/setup.sh
bash ../native_modality_v1/infra/fetch.sh qwen
py=/tmp/reflex-v1/venv/bin/python
model=/tmp/reflex-v1/qwen
winner=$("$py" -c 'import json; print(json.load(open("results/selection.json"))["winner"])')
"$py" interactive/console.py --backbone "$model" --adapter "adapters/$winner.safetensors" \
  --db .runs/personal.sqlite --artifact-dir .runs/personal --a 1 --b 3 --grant-word 0
```

Enter a request to create an application, then use `step 0,2`, `inspect Read A.`, `modify Set A to 7.` and `step 0,16,2`. Inspection returns the live value and supplies it to the edit model as numerical input. A revision check guards the subsequent write. The session's private local ticket permits model-free resumption. The grant limits the editable region to the four bytes of A. Free-form requests can fail compilation or run with incorrect behavior. [Interactive commands](interactive/README.md)

For a fresh, functionally checked model run with recorded inputs and outputs, substitute a recorded demonstration ID into:

```bash
"$py" evaluation/demo.py --backbone "$model" --adapter "adapters/$winner.safetensors" \
  --id "$task_id" --out .runs/fresh-demo --max-tokens 384
```

Choose a fresh output directory for each attempt. The demo retains a failure record when generation, inspection, modification, rejection or model-free resumption fails.

## Training and evaluation

The official RunPod connector accepts the contents of [pod.json](infra/pod.json) as the create-pod body. Check live capacity, current pricing and remaining budget before provisioning. Copy a clean checkout to the Pod, open a tmux session and run `bash infra/retrain.sh` from this directory. The script makes a separate working copy, installs the v1 dependencies, fetches the pinned backbone, trains the arms and evaluates fresh generations. It prints the new checkpoint and results paths. Copy those artifacts locally before teardown. For individual phases, see [screen.sh](infra/screen.sh) and [study.py](infra/study.py).

The assembly control uses Qwen's original language head. Direct semantic native uses fixed numerical input and output anchors plus learned low-rank adjustments. During progressive training, original assembly spans migrate to numerical operation IDs, then direct register IDs; labels, memory operands and constants remain textual until the full numerical stage. Intermediate labels select their corresponding language or native loss head during supervised training. The final model exports only the v1-compatible numerical head, LoRA weights and fixed anchors. Inference uses the same generic grammar and Rust dispatcher across native arms. [Curriculum](curriculum.py) · [V1 causal diagnostics](diagnosis/README.md) · [Auxiliary composition training](transfer/README.md)

The [generation records](results/) include all final greedy and stochastic attempts, failed compilations, numerical path instrumentation and measured transformer calls. Execution uses Unicorn. Latency measurements refer to model inference and executable construction. The study does not measure native CPU frame throughput.
