# Frozen 7B request-encoder comparison

This prospective extension follows the assembly screen and precedes inspection of storage test outcomes. It asks whether pretrained interpretation of the user request transfers to the storage controller. Retain the existing hash-feature treatments as controls. Fit additional frozen-encoder interactive-with-memory controllers at seeds 42, 91 and 137. Fit frozen-encoder direct and matched assembly controllers at seed 42. Every fit uses full training coverage, the existing sampler, 600 updates, hidden width 96, batch 24 and learning rate 0.003. Use final update 600 for every comparison. The primary endpoint is exact initial and two-arrival filesystem success on the same frozen storage panel. Report counts for independent wording and each remaining cohort. The learned helper library, feedback, oracle and live conditions follow the corresponding existing arms.

Use Qwen2.5-Coder-7B-Instruct at revision `c03e6d358207e414f1eca0bb1891e29f1db0e242`. Give the frozen decoder the raw user request with no system template, added tokens or labels. Compute one BF16 forward pass. Mean-pool the final hidden states over input tokens in FP32, apply a fixed Gaussian projection to the original 1,024 request features and normalize the vector to unit Euclidean norm. Generate the projection on CPU with NumPy PCG64 seed 20261203 and standard-normal FP32 entries. No gradient updates the decoder or projection. No text output or language-model output head enters native action selection. The assembly control receives identical request features and emits its usual mnemonic tokens.

The fitting cache is restricted to training requests plus the four training helper lessons. No validation, test, layout metadata, oracle result, executable or target is an encoder input. The original design reuses familiar request strings on fresh layouts. Report this overlap as a property of the frozen corpus. Evaluation uses a distinct cache built on demand from model input only. Log actual encoder forward calls, input-token count, wall time including tokenization and synchronized encoding, action generation time, and cache hits. Reuse an embedding for identical prompts during repeated panel conditions. Start with an empty request cache for each live generation. Report cold request latency separately from the warm panel schedule. Action generation and runtime execution stay online on every trial. This compares a frozen language representation while preserving the number of trainable controller weights. The pretrained condition consumes additional inference compute.

Use the existing storage preregistration, corpus split, independently checked file and value bindings, immutable adapter exports and recorded numeric replay rules.

## Execute on the provisioned GPU

Bootstrap and verify the existing 7B weight shards with `infra/bootstrap.sh`. From the repository root run the two stages in order.

```bash
cache=${REFLEX_V1_CACHE:-/tmp/reflex-v4-cache}
out=${REFLEX_V4_OUT:-/workspace/v4-out}/request-encoder
for stage in fit evaluate; do
  "$cache/venv/bin/python" -m experiments.native_modality_v4.request_encoder "$stage" \
    --model "$cache/qwen7" --output "$out"
done
```

Each stage loads the source model once. The root manifests record source file checksums, projection checksum, software versions and encoder calls. Every generation records its feature digest and whether an actual encoder call occurred. The five subdirectories have the same adapter, evaluation record and summary formats as the baseline controller. Use the existing deterministic storage replay on their archived packet records. Evaluating a conditioned adapter requires the same encoder specification recorded at fit time.

## Independent cold repeat

For every exported controller, repeat all four helper requests, the lexicographically first independently worded test request, and both live requests. This seven-request subset per adapter was fixed before examining any storage score. The independent job reloads the 7B weights, controller exports and original records, recreates the filesystems, disables feature reuse, and checks raw numerical actions, receipts, feature digests, model-free arrivals and the resulting state. The original pass and failure records remain the source of the primary scores. Cold means the request embedding is recomputed while weights are resident. Model load time is outside request latency.

```bash
"$cache/venv/bin/python" -m experiments.native_modality_v4.encoder_cold \
  --model "$cache/qwen7" --output "$out"
python3 -m experiments.native_modality_v4.encoder_metrics "${REFLEX_V4_OUT:-/workspace/v4-out}"
```

The paired summary checks matching request, law, layout and controller configuration, reports both directions of disagreement, and separates the time for pretrained encoding from control on the complete panel.
