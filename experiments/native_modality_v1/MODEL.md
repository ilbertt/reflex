# Model integration

Both comparison arms use the loaded Llama or Qwen2 decoder and the same natural-language description of the frame ABI. A single arm instruction selects compact uasm or numerical output. The numerical arm appends an embedding for BEGIN. At generation time the model has only the request and its own earlier outputs. The assembly arm feeds its response through the original language head; the native arm never calls that head. Both apply rank-8, alpha-16 LoRA to q_proj, k_proj, v_proj and o_proj in every layer. The backbone stays frozen during training. Inference merges the learned low-rank updates once.

## Numerical vocabulary

Let V be the loaded language embedding table's row count (including unused padding rows). Language IDs are below V. The numerical head scores local rows independently and feeds predicted IDs back to the transformer at V plus the local row number.

| Local row | Purpose |
| --- | --- |
| 0–803 | RABI v0 words; holes remain reserved by the grammar |
| 804 | BEGIN, a model input marking the switch to computation |
| 805 | PAD, used for masked positions |
| 806 | EOS, supervised after the final word during training |

The constrained decoder stops as soon as the generated RABI COMMIT completes the stream. This saves an extra model pass for the terminal EOS. In unrestricted mode an early model-only EOS can terminate an incomplete stream. BEGIN and PAD never enter the command stream. The returned native ID list is already in the ABI's local namespace. It goes directly to the binary linker. The API does not first decode a string or parse a command-line expression.

The pinned Qwen2.5-Coder model has V=151936 (28 layers, hidden width 1536). Its numerical word interval is 151936–152739 and its controls are 152740–152742. The pinned Zero-App model has V=130560 (42 layers, width 2048), corresponding to 130560–131363 and 131364–131366. These are model-local numerical head rows; the v1 run has no raw-byte arm. Qwen's tied language embeddings remain tied. Zero-App's language embeddings and LM head remain untied. At rank 8, the assembly/native trainable parameter counts are 2,179,072 / 2,217,367 on Qwen and 4,300,800 / 4,347,287 on Zero-App. The training log records the actual chosen arm and configuration. [Qwen checkpoint config](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/blob/2e1fd397ee46e1388853d2af2c993145b0f1098a/config.json) [Zero-App checkpoint config](https://huggingface.co/alesha-pro/I-Deleted-Linux-ZeroApp-2B/blob/e3dd18c9f97bda59264b8b9010fb4e5d3d2e6ede/config.json)

Each of the 807 rows has an input anchor and an output anchor. With semantic initialization the anchors are averages of pretrained embedding/projection rows for each symbol's short spelling. In the random ablation a seed and sampled standard deviation of each pretrained matrix determine the anchors. Those full-width anchors remain fixed. Trainable coefficients (807 × 16) and a trainable basis (16 × hidden width) jointly produce a shared input/output delta. A separate 807-vector trains output biases. This makes the native arm's additional parameter count exactly 807 × 16 + 16 × hidden width + 807. Training touches these parameters and attention LoRA. Training and legacy adapter loading construct anchors at initialization. A bundled native adapter reads fixed numerical tensors from disk, skipping mnemonic spelling and tokenizer loading during engine construction.

## Training and evaluation

`train.py` applies loss only to response positions. The assembly objective projects supervised hidden states through the frozen language head in chunks of 128, to limit the memory needed for the full-vocabulary softmax. The native objective scores all 807 rows. Syntax masks are applied during constrained generation. A fresh seed-42 sampler chooses batches from rows marked train; there is no length truncation. An oversized example raises an error with the example ID. Each optimizer step clips the gradient norm to one. The training log records trainable and frozen parameter counts, learning rates, target tokens per step, wall time and peak allocated CUDA memory.

```bash
python train.py --backbone /path/to/checkpoint --arm native \
    --corpus dataset/verified.jsonl --out /tmp/native-pilot \
    --steps 100 --batch-size 4 --init semantic --seed 42 --save-at 50,100
```

For the matched text condition, replace `--arm native` with `--arm assembly` and use a separate output directory. With `--resume /tmp/native-pilot`, steps are additional updates; intermediate checkpoint numbers are absolute. Resuming restores weights, optimizer state, effective learning rates and the sampler's random state. An optional `--replay` file may add verified train-only examples whose prompts and families already belong to the original training cohort. Verification of those candidate programs is the caller's responsibility. The trainer rejects out-of-cohort replay prompts.

`modeling.load_for_inference(backbone, adapter_or_none, arm)` loads an isolated inference engine. `engine.generate(prompts, max_tokens, constrained=True)` uses left padding with explicit position IDs, the pretrained attention KV cache and batched greedy next-token selection. For train-only candidate collection, pass a positive temperature, a top-k and a random seed. Constrained native decoding consumes only the prefix through the incremental grammar. A reported pass includes the first next-token decision made by prefill. Per-row generation time measures elapsed batch wall time until that row stopped, including the shared prefill. Batch time is counted once per batch. Do not sum per-row times to estimate wall-clock throughput. Model-generated text is extracted only in the assembly arm. The original, unmodified model can be evaluated by passing None as the assembly adapter.

The tiny integration tests cover a real one-layer Llama and Qwen2, gradient updates for both paths, saved adapter reload, seeded native sampling, batched cache use and native decoding with both text decoding entry points patched to throw. Use the same Transformers/PyTorch versions as the GPU run when reproducing model outcomes.


## Portable adapter

Run `python export_adapter.py /path/to/checkpoint /path/to/native.safetensors` for the terminal or evaluator. This exports the adapter specification and trainable tensors in their original dtype, with no optimizer, sampler or training history. Pass the exported file or a complete training checkpoint to `load_for_inference`. To select a device explicitly, use `device="cuda:0"` or `device="cpu"`. The loader reads files onto CPU, checks expected names and shapes, then copies tensors to the selected device. The pretrained weights and original tokenizer are separate dependencies. The integration test checks bitwise identity of every exported trainable tensor and exact regeneration of sampled local IDs from the full and compact checkpoints on the same backend. CPU uses FP32 and CUDA uses BF16 for the backbone, so the two backends can yield different samples.


## Language-side retention probe

`retention.py` compares the original Qwen language model with the assembly and native adapters on twelve fixed Python, SQL, JavaScript, Java and Rust fill-in tasks. The model sees each task through Qwen's ordinary chat template. It scores two predetermined continuations independently using their mean next-token log probability. The probe always uses the pretrained language embeddings and LM head. The two adapted conditions include their learned attention LoRA updates. It records both alternatives, token-level scores, paired margins, ties and the count of preferred correct continuations. It does not execute the snippets. These twelve items can reveal a language preference change on this sample; they cannot establish broad retention of programming capability.

At rank 8 on Qwen the numerical arm has 38,295 more trainable parameters than the assembly arm (1.76% relative to assembly). Both update identical attention subspaces and receive the same number of optimizer steps in the matched pilot. More supervision positions per program or an additional learning rate for numerical rows can affect outcomes; report actual target-token counts and wall time along with parameter counts. A later execution-feedback extension is a distinct condition.

## Execution preference extension

`preference.py` consumes native draw logs from the training split and the starting supervised adapter. It requires a matching train ID, prompt, family, completed numerical stream and a logged functional label. Each unique candidate is linked, run against public training checks and, if it passes those, run on fresh seeded inputs for the same training task. Candidates that fail to link, disagree with the logged label, or duplicate the same stream for the prompt cannot supply a pair. A pair contains distinct executed outputs for one prompt with opposite verified outcomes. This training route never substitutes a reference program for a model draw.

The frozen reference scores are computed once before parameter updates. Each score is the sum of teacher-forced next-word log probabilities under the grammar-legal distribution at unit temperature, including the sampled COMMIT. The candidates' sampling temperature and top-k affect collection only. DPO minimizes `-logsigmoid(beta * (policy_margin - reference_margin))`, where each margin is the chosen sequence log probability minus the rejected sequence log probability. Default beta is 0.1. The default 50 AdamW updates use a 5e-5 learning rate and two distinct prompt IDs per step. No task oracle enters generation logits. The preference log records source hashes, candidate verification, every eligible pair, reference and final scores, training loss and throughput. The portable weights are saved as `adapter.safetensors` in the output directory. Held-back functional comparisons determine whether this extension transfers beyond its training pairs.


### Fixed numerical anchors for deployment

Add `--backbone /path/to/pinned-qwen` to `export_adapter.py` when exporting any native checkpoint or legacy safetensors adapter. The exporter constructs the fixed input/output anchor tables once, offline, using the checkpoint's BF16 language weights and original initialization seed. It stores them as `anchor.inputs` and `anchor.outputs`, each 807 × hidden width, alongside the original trainable tensors. Existing bundled files retain their stored anchors when re-exported. At deployment the loader validates their names, shapes, dtype and format. Loading a bundled native model calls neither the tokenizer nor the mnemonic initialization function. On the first request the engine loads the original tokenizer for the natural-language input and fixed ABI prompt; generated numerical words never pass through it. The bundled and legacy paths produce identical anchor and projection tensors and sampled numerical outputs under equivalent BF16 settings.
