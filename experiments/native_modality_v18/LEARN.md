# Frozen request features and symbolic decoding

The language model remains in evaluation mode throughout. Its pinned Qwen revisions and CUDA dependencies are shared with [v17](../native_modality_v17/train/README.md). Two independent decoders use layer-normalized, final hidden states for every human-request token. The training gradients end at the decoder input. This separates numeric interface learning from damage to language parameters. No training source, compiler output, gold plan, hidden case or diagnostic text output is supplied during graph generation.

On Boat, run the random-tensor tests and build a bounded R16 library for the Linux GPU environment.

```sh
OMP_NUM_THREADS=1 python -m unittest experiments.native_modality_v18.test_learn
cc -std=c11 -O2 -shared -fPIC experiments/native_modality_v16/abi/vm.c -o /tmp/machine.so
```

Transfer this library and the verified pairs to RunPod. Use a fresh output directory for each configuration. The pilot takes the four shortest distinct graph opcode sequences from train. The first candidate from both graph policies must pass the public examples on all four. Before and after responses must agree exactly. Test requests never enter pilot selection.

```sh
python -m experiments.native_modality_v18.learn --pairs "$PAIRS" --vm /tmp/machine.so --out "$OUT" --stage pilot --model small --seed 18
python -m experiments.native_modality_v18.learn --pairs "$PAIRS" --vm /tmp/machine.so --out "$OUT" --stage full --model small --seed 18
```

Use seed 19 for replication. Change the model to coder for the stronger backbone. The optional local model path should contain the corresponding pinned snapshot. Each run exports two strict-reloaded safetensors containing the complete readout state including the sorted field alphabet. Instantiate Decoder with the recorded feature width, saved alphabet converted to a list, and hierarchical flag. The generation routine takes one request's cached normalized token states, their valid mask, the public examples and a bounded machine runner. The context is recomputed per condition. A guard aborts on language projection, text generation or decoding while preparing features, fitting and rolling out. Offline stock text is greedy with the identical system contract, batch partition and 220 token maximum before and after each run.

## Controls

Both readouts share a 128-channel shifted GRU, token attention, an opcode head and conditional field distributions. The field alphabet includes 0 through 31 and training literals. Unseen larger literals cannot be emitted. Only active fields survive serialization. Use 300 AdamW updates by default with gradient clipping at 1, batches of up to 16, cosine decay from 0.0025 to 0.0004, final checkpoint and identical request draws across arms. The objective adds opcode cross entropy and twice the mean field cross entropy. Hierarchy adds mean hole classification loss. These remain supervised objectives with one target per example. Functional scoring admits different correct implementations.

* Symbolic emits complete six-word actions.
* Hierarchy emits functions, blocks, parameters, dependencies and control flow, replacing arithmetic and comparisons, input or state reads, and length or move operations by three internal categories. A bidirectional GRU over the completed plan selects the operations in parallel within those categories. All other operations are determined at planning time. The internal categories never cross the executable interface.
* Interactive starts from the same hierarchical greedy proposal. After failure it scores one substitution under the learned conditional distributions, restricting pointer choices to available block values and prioritizing unresolved pointers. The numeric edit API applies the change to a speculative copy. Valid anchors require a valid edited graph. Resolve ties deterministically. Keep the best parent according to validity, public successes, then open and unresolved counts. Stop at public success. When no eligible substitution exists, sample another plan. This is a hybrid learned proposal and deterministic controller, with no separately trained repair head.

The shared upper bound is four complete candidates, 96 actions and a stop per trajectory, one optional fill pass, and 50,000 VM steps per public case. Greedy comes first, then top four sampling at temperature 0.8 for noninteractive alternatives. The cap limits attempts, without equalizing observed time. Candidate elapsed seconds include graph validation and public VM evaluation. Passes count autoregressive steps, dense revision scoring and fill calls. A single shared frozen feature prefill is reported separately. Text seconds are amortized per batch.

The predictions file contains request IDs, before and after strings, three candidate lists, and separate post-rollout diagnostics. Teacher predictions condition on reference prefixes. Hierarchical teacher fills see only that prefix and current predicted row. Structure predictions condition bindings on the aligned gold operation or operation category. Hierarchical structure additionally sees the full gold skeleton for filling holes. These diagnostic probes never edit diverged free trajectories. Predictions are offline evidence and are never parsed as model control requests.
