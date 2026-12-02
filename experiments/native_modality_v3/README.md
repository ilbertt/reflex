# Reflex v3

Reflex v3 evaluates three ways to construct executable applications and a separate model for editing exact user-supplied values. The native constructor reads a natural-language request and emits numerical ABI symbols. The workbench links those symbols, then runs the application on a bounded worker independently of the model. The binding model selects field and integer references, leaving exact arithmetic and transactional writes to the runtime. [Preregistered comparison](PREREGISTRATION.md) · [Study report](REPORT.md) · [Machine-readable results](results/metrics.json)

## Replay a clean checkout

Use Python 3.12 with the [v1 dependencies](../native_modality_v1/requirements.txt), Rust and Cargo. From this directory:

```bash
tmux new-session -s reflex-v3-replay 'bash reproduce.sh'
```

Set `REFLEX_V3_PYTHON` to an existing interpreter if needed. The script restores checksummed research records from the public GitHub releases or local object stores, rebuilds v3 applications from their independent generators, runs unit and isolation checks, re-executes saved model outputs, verifies typed transactions, checks framebuffer recordings, and reconstructs the metrics. A local v3 evidence store can be supplied through `REFLEX_V3_STORE`. Private optimizer archives are needed only to resume training or compare deployment weights to their training checkpoint.

## Run the workbench with fresh generations

On a prepared CUDA host, fetch the base model and build the numerical bridge. From this directory:

```bash
bash ../native_modality_v1/infra/setup.sh
bash ../native_modality_v1/infra/fetch.sh qwen
py=/tmp/reflex-v1/venv/bin/python
model=/tmp/reflex-v1/qwen
name=$("$py" -c 'import json; print(json.load(open("results/selection.json"))["live_model"])')
"$py" workbench/console.py --root .runs/my-empty-workbench --backbone "$model" \
    --adapter "adapters/$name.safetensors" --binder adapters/binder.safetensors --patch-adapter adapters/observed-block-42.safetensors
```

Choose a fresh workbench directory to begin with zero applications. Its console accepts free-form application requests, keyboard/pointer events, structured inspection, native state edits, block replacement, rollback and export of observed pixels. Private word-file volumes can be mounted using capabilities. A new process can resume an existing application from that directory without a model. [Workbench commands and storage contract](workbench/README.md)

To exercise the six fixed demonstration requests with fresh model inference, run the following in a monitored tmux session:

```bash
"$py" workbench/build.py --out .runs/workbench.jsonl
"$py" workbench/demo.py --corpus .runs/workbench.jsonl --backbone "$model" \
    --adapter "adapters/$name.safetensors" --binder adapters/binder.safetensors \
    --out .runs/my-fresh-demo
```

The measured demo program reports failed generations as well as successes. Its oracle checks are outside the live construction path. Use `workbench/replay.py` instead to execute already recorded IDs, edits and frames. [Live records](results/demos/) · [Typed binding protocol](binding/PROTOCOL.md)

## Repeat training

Check the current capacity, remaining allowance and GPU price in the official RunPod connector. The study used one secure 24 GB RTX A5000. The connector accepts [pod.json](infra/pod.json) as the create-pod body. On that host run `tmux new-session -s reflex-v3-train 'bash infra/retrain.sh'`. This creates a separate training directory. It hydrates v1/v2 data, verifies the frozen corpus, repeats the two historical progressive fits, trains the binder and nine primary Qwen models, selects the live native model on validation, and evaluates the prescribed secondary experiments. Archive the outputs and checkpoints before deleting the Pod. Timing and final prices depend on the deployment. [Shared corpus and learning curves](results/) · [Support ablation](coverage/PROTOCOL.md)

Large generated datasets and raw attempt logs live outside ordinary Git blobs. The two v3 input generators deterministically rebuild the training corpus. The checksummed evidence release restores the original generation records. Base-model weights are fetched at a pinned upstream revision. The [history repair and branch map](../../research-archive/REPAIR.md) identify the original v2 commit and explain private backup recovery.

## Archive locations

The primary, progressive, enriched-workbench and observed-block adapters are small trained LoRA exports. The binder is a standalone learned pointer model. These portable inference files are committed under [adapters/](adapters/). Each native LoRA export includes its numerical input and output anchors. The pinned Qwen backbone remains a separate download.

The private optimizer archive on the owner's Mac is `~/Reflex-Archives/native-modality-v3/optimizer-checkpoints.tgz`. Verify it with `python infra/check_backup.py ~/Reflex-Archives/native-modality-v3/optimizer-checkpoints.tgz`. To resume a particular private checkpoint, extract its named directory from the tarball to a fresh local path. For example, `./models/direct-42/` contains the final seed-42 checkpoint and earlier snapshots. The inventory includes per-checkpoint byte counts and SHA-256 digests. The extra clean verification pilot is in `clean-pilot.tgz` beside that archive. The research-only v3 archive has the full recorded attempts and regenerated dataset inputs; restore them with the commands in [reproduce.sh](reproduce.sh). [Checkpoint inventory](results/checkpoints.json) · [Research asset manifest](results/artifact-manifest.json)
