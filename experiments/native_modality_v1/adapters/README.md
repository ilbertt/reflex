# Trained adapters

These safetensors contain the trainable parameters learned in this experiment and the numerical adapter configuration. Load them on the pinned Qwen2.5-Coder-1.5B-Instruct backbone. The base checkpoint has SHA-256 `c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8`. The base authors' license is included in [BASE_LICENSE](BASE_LICENSE).

| File | Training state | Intended use |
|---|---|---|
| assembly.safetensors | 400 supervised updates | Primary assembly control |
| native.safetensors | 400 supervised updates | Primary numerical program model and editable tile demo |
| edit.safetensors | 400 native program updates followed by 100 numerical control updates | Read or change one authorized four-byte state word |
| assembly-views.safetensors | 400 original, 100 expanded-program and 200 description-augmented updates | Final assembly comparison |
| native-views.safetensors | Same program and description schedule as assembly-views | Final native comparison and ordinary-language input-counter demo |

The three native files each contain two fixed 807 × 1536 BF16 anchor tables and 227 trainable tensors. Export with `python export_adapter.py ORIGINAL BUNDLE.safetensors --backbone /path/to/pinned-qwen`. To independently compare the three legacy files with the shipped bundles on CUDA, use `python infra/verify_exports.py --original /path/to/legacy-adapters --bundled adapters --backbone /path/to/pinned-qwen --out /tmp/exports.json`. Legacy files can be obtained from commit `a1ccb318af11`. [Measured equivalence and digests](../results/reproduction/exports.json)

The four independent deterministic pilot checkpoints are saved locally in `.runs/deterministic-checkpoints.tar.gz` (SHA-256 `e699e38b8b8f0ce01840970f459ce0b87e963035c25890f4784e236c85af97a6`). Checkpoint files include run metadata and elapsed times. Compare parameter tensors and optimization traces for training determinism. [Checkpoint file hashes](../results/reproduction/deterministic/checkpoints.sha256)

The local workspace also contains the 19 resumable training checkpoints, including optimizer and sampling state, under `.runs/optimizer-checkpoints.tar.gz` in the experiment directory. The archive SHA-256 is `5e216ef31455c48e4d7a338b5f44b82d0830089330f0c7e3eb5622aa14c3ab91`. It is stored outside Git. Verify with `python infra/verify_checkpoints.py .runs/optimizer-checkpoints.tar.gz` from the experiment directory. To resume, extract the archive to a separate directory and supply the relevant `runs/<name>` to `train.py --resume`. A clone includes all five inference adapters, verified datasets and reproduction scripts. [Per-checkpoint digests](../results/checkpoints.json)
