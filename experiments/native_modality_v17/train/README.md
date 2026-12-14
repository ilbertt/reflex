# Numerical decoder experiments

The v16 pilot collapsed the final request states into one mean vector, scored four independent attributes against phrase centroids and lowered those attributes to a scan. Even an oracle ranker was limited to the 120 scan programs. That experiment had no learned instruction vocabulary, response prefix, register pointer, control-flow target or stop decision to diagnose. Here a step emits a single numerical R16 operation with three integer fields. No study-case labels or successful test answers are needed by the free generator.

## Conditions

The pretrained checkpoints are the two pinned in [v16](../../native_modality_v16/study/infer.py). Hugging Face [Qwen2DecoderLayer in Transformers 4.51.3](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen2/modeling_qwen2.py#L210-L260) is rerun with the original causal attention block and rotary positions. All lower layers are frozen. Cache the residual **before** the last block, one vector per prompt token. Concatenating shifted numerical rows after these vectors is causal because no prior layer can see a later position.

* **vocab** learns a numerical beginning vector, positions, opcode embeddings and three operand embedding banks. It predicts 22 operation classes including stop and three unconstrained field IDs independently. No completion grammar fills unused fields.
* **structured** conditions field queries on the opcode and operand role. Dot products point at entries in the same three embedding banks used for input. A nameable register is 0–15. Branch and call targets are 0–39. Immediate literals are −16–63. The array kind is 1 or 2. Unused fields must be zero. These masks do not enforce program length, register provenance or heap liveness. The independent R16 validator and checked runtime enforce those rules. The opcode itself selects the field types.
* **lora** additionally trains rank-eight additive factors on the final block's query, value, output and MLP down projections. Left factors use Kaiming initialization and right factors start at zero. Scale is 2. Frozen originals are intact. The pilot uses this architecture.
* **distill** adds source-span supervision only during optimization. Divide the normalized hidden states of the offline teacher function body into monotonic, approximately equal spans with adaptive average pooling to the number of R16 rows. Align the last text marker to numerical stop. This is a coarse source-order prior. It does not assert token-to-instruction identity. A learned projection into the shared numerical readout space receives a 0.20 auxiliary action loss, and numerical states receive a 0.35 cosine loss to its detached output. A privileged probe scores full reference-source representations separately after ordinary free generation.
* **text** updates the same four low-rank projection pairs from cached pre-final token states of the paired chat request and verified response. Train only on response-token cross-entropy, including EOS. At evaluation use the conventional complete causal language model with this adapted last block. **unadapted** uses the original complete chat model. Both use the same Python contract and stop after at most 220 generated text tokens. Their output is restricted to the offline diagnostic judge.

The numerical branches share a 128-channel recurrent decoder and request-token attention. A query derived from the previous row and position attends to the original token-level request residuals, in parallel with attention inside the Qwen block. The joint representation combines both paths with the row embedding. This additional trainable pathway can learn regularities independently of LoRA. A numerical gain alone does not establish that the model transferred its original programming knowledge. The normalized request means emitted alongside results are a separate historical readout control.

## Budget and execution

On Boat, the random tiny-transformer checks use Python 3.11, PyTorch and transformers==4.51.3. They exercise numerical domain masks, next-position isolation, zero-delta equivalence to the HF last block, gradient routing and the no-text instrumentation. No pretrained download is needed.

```sh
OMP_NUM_THREADS=1 python3 -m unittest experiments.native_modality_v17.train.test_decoder
```

Use a BF16-capable RunPod GPU for pretrained runs, with Python 3.11, CUDA PyTorch, transformers==4.51.3, NumPy, safetensors and Accelerate. Use a distinct output directory for each rerun. First require a successful pipeline gate. The default gate uses the four shortest distinct training programs of at least three rows (ties by ID), 180 updates and exact greedy reproduction with a stop marker on all four. This is a deliberate overfit test. The pilot is held separate from transfer estimates.

```sh
p=experiments.native_modality_v17.train
python -m "$p.run" --pairs "$PAIRS" --out "$OUT" --stage pilot --model small
python -m "$p.run" --pairs "$PAIRS" --out "$OUT" --stage full --model small --seed 17
```

For the independent replicate, limit arms with `--arms structured lora distill`. Use `--model coder` only within the confirmed budget. All matched active arms within a run use the same seeded batch draws, fixed final update and the same underlying programs. AdamW uses a cosine decay to 15% of each base rate, with base rates 0.003 for decoder components and 0.0015 for low-rank factors. Sequence lengths, trainable parameter counts and actual GPU costs differ. Raw synchronized timing separates cache preparation, fitting and rollout. Numerical rollout measures decoding from cached request states. Text rollout includes full prompt prefill. Timing is not directly interchangeable across modalities.

Each output directory is MODEL-SEED-ARM. The adapter includes only trained parameters, stored as safetensors. Training checks changed embeddings and heads and verifies the exported tensors byte-for-byte on reload. For a numerical arm with matching metrics and original pretrained weights, this command emits the 1,540-byte little-endian R16 record for independent validation. No reference function is required.

```sh
python -m "$p.predict" "$OUT/small-17-lora" "Your human request" /tmp/unverified.bin
```

Outputs remain unverified. Never install a raw prediction without confirmation and validation. The adapter reload command does not execute programs. No adapter is implicitly loaded by the freestanding guest.

## Evidence contract

Each record in predictions.json names a dataset ID. The free list contains greedy then bounded independent sampled trajectories conditioned on the request only. Alternatives sample the four highest scores at temperature 0.8. Stop flags are explicit. The first 40 rows are retained if termination fails. Op 0 means finish and has no R16 opcode. An instrumented guard raises on a language-head projection, text generation call or text decode during numerical rollout. Decision logits feed numerical rows directly. The JSON file serializes observations strictly for offline analysis.

Reference-prefix diagnostics run after rollout. Teacher rows use the predicted operation. Teacher_op rows bind fields under the reference operation. Both include a separate stop prediction. The distill arm additionally uses privileged reference-source states only for post-hoc diagnostics. The text field in separate comparator files contains offline diagnostic generations, never a native inference input. For examples outside training, apply interventions only on aligned positions with the documented reference prefixes. Compare actual hidden execution and invalid/abstained outcomes separately from instruction metrics.
