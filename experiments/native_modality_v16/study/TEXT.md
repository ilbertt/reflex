# Frozen text diagnostic and features

The paired models are [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775), the source of the v9 guest backbone, and [Qwen2.5 Coder 7B Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/tree/c03e6d358207e414f1eca0bb1891e29f1db0e242), a larger coding-specialized checkpoint under Apache 2.0. The similar architecture permits the same request-only feature extraction and function-writing protocol. A 24 GB GPU can accommodate 7B weights at two bytes per scalar and short batched requests. Both diagnostics use pretrained precision when BF16 is available. The smaller model's result does not measure guest quantization, Reflex native heads or its executable cache.

Run the witnesses on Boat first, from the repository root with Python 3.11 and assertions enabled.

```sh
v=experiments/native_modality_v16
p=experiments.native_modality_v16.study
cc -std=c11 -O2 -fPIC -shared "$v/abi/vm.c" -o /tmp/vm.so
python3 -m "$p.oracle" /tmp/vm.so
python3 -m unittest "$p.test_study"
```

On RunPod use CUDA PyTorch, Transformers with Qwen2 support, Accelerate, safetensors and NumPy. Revision pins are in infer.py. The optional --local path must point to a separately verified copy of the exact pinned checkpoint. A fresh cache needs room for both checkpoints. The model diagnostic never imports oracle.py. Use a separate output directory per model.

```sh
p=experiments.native_modality_v16.study
python3 -m "$p.infer" --model small --out /tmp/small --extra /tmp/train-prompts.json
python3 -m "$p.infer" --model coder --out /tmp/coder --extra /tmp/train-prompts.json
```

The optional extra file is a JSON list of language-only training requests. The first 16 entries of prompts.json flatten goals.json in document order with consecutive pairs. Extra requests follow. features.npy has one float32 vector per row. Input to those features consists solely of the request bytes tokenized without wrapping or generation. Average the model's final normalized layer over non-padding prompt tokens, then normalize the resulting vector to unit Euclidean norm. Extra requests never enter text generation. Every text answer uses a separate chat context with the fixed contract in infer.py. run.json records batch sizes, decoded token counts, hardware, precision, load time and forward/generation timing with synchronization. CUDA event intervals can include launch gaps. Process CPU time is host activity during the same operation. Neither is a standalone guest latency measurement.

Transfer the four files in each directory to Boat and verify the feature digest in run.json. Before publication inspect the text for unsafe or private material. No checkpoint data, hidden vectors or generated text belongs in ordinary Git blobs.

```sh
python3 -m experiments.native_modality_v16.study.score /tmp/small > /tmp/score-small.json
python3 -m experiments.native_modality_v16.study.score /tmp/coder > /tmp/score-coder.json
```

The offline judge strips at most one surrounding code fence, then parses a single f(xs,state) function. The interpreter allows integer arithmetic, conditions, local assignment, bounded loops, slicing, flat numerical lists, tuple returns, comprehensions, selected builtins and count. It rejects imports, arbitrary method dispatch, I/O, nesting of user functions, mutable list operations, annotations and explanatory prose. No Python code object is executed. Checks apply to visited nodes. Limits include 4,096 characters, 350 syntax nodes, 160,000 visitor steps per case, 128 elements per materialized sequence, signed i32 arithmetic and exponents at most 8. This diagnostic can reject valid general Python. Unsupported output is reported separately from a wrong result or runtime error. A failed trial stops at the first discrepancy. No retries, hidden examples or manual repairs count as successes.

The diagnostic is an empirical lower bound under the stated subset and budgets. The textual environment includes high-level functions such as sorted whereas the R16 witness uses a loop and an allocated copy. Similar success does not imply equivalent work or an advantage for either execution path.

## Recreating the supervision inputs

From the repository root on Boat run `python3 -m experiments.native_modality_v16.native.atoms > /tmp/train-prompts.json` and transfer that JSON list to RunPod. The recorded environment used PyTorch 2.15.0+cu132 and Transformers 4.51.3. Use a matched CUDA stack. An incompatible optional torchvision installation prevented the first model import. Removing it in the disposable pod allowed both text-only inference workloads to run. No model predictions had been received before that fix.
