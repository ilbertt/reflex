# Portable inference adapters

Use the pinned Qwen2.5-Coder-1.5B-Instruct backbone fetched by the v1 fetch script. All weights are safetensors. Native exports include 227 trainable tensors and both fixed 807 × 1536 BF16 anchor tables. The language tokenizer handles user input. Numerical programs travel directly from the model's native output channel to the ABI linker.

| Export | Role |
|---|---|
| `direct-42-1000`, `direct-91-1000` | Selected native method under two independent seeds |
| `assembly-42-1000`, `assembly-42-600` | Equal-update and validation-selected assembly controls |
| `progressive-42-1000` | Long progressive semantic migration |
| `interleaved-42-300` | Early mixed batches with full numerical responses |
| `transfer-42` | Native training with 96 additional verified compositions |
| `feedback-42` | Native continuation with execution-verified replay |
| `historical/v1-100-{assembly,native}` | Inference exports from the preserved deterministic v1 checkpoints |

[File sizes and SHA-256 digests](../results/checkpoints.json) · [Backbone license](../../native_modality_v1/adapters/BASE_LICENSE)
