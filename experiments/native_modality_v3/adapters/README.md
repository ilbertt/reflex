# Reflex v3 inference exports

| File | Measured role |
|---|---|
| `direct-42.safetensors` | Validation-selected primary numerical constructor, 1,000 updates |
| `progressive-42.safetensors` | Matched progressive numerical constructor, 1,000 updates |
| `workbench-direct-42.safetensors` | Separate 300-update workbench-enriched continuation of the selected constructor |
| `observed-block-42.safetensors` | Separate 200-update observed-block patcher trained on 72 state-conditioned transitions |
| `binder.safetensors` | Standalone 44,532-parameter field, operation and value selector selected at step 100 on validation |

The first four exports use Qwen2.5-Coder-1.5B-Instruct at the revision and SHA-256 verified by the [fetch script](../../native_modality_v1/infra/fetch.sh). Each carries the 227 learned tensors and two fixed BF16 numerical anchor tables. The deployed output channel emits ABI IDs. The binder loads independently of Qwen and emits typed transaction IDs. [Backbone license](../../native_modality_v1/adapters/BASE_LICENSE) · [File identities](../results/checkpoints.json) · [Tensor and fresh-output verification](../results/reproduction/exports.json)

For ordinary creation point the workbench at the constructor with `--adapter`. Use `--binder` for field edits and `--patch-adapter` for the learned executable change. Remaining per-seed study models are available from the private resumable checkpoint archive listed in the [experiment instructions](../README.md).
