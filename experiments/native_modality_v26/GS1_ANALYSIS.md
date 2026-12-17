# Native decision provider | source audit

Pinned [BIGAI GS1](https://github.com/bigai-nlco/GS1/tree/5fd603679c45762ac5f80de4a2c5a8809b0f4e37)
and the following Hugging Face model revisions. Source and model cards specify
Apache-2.0. Fetch upstream files by revision; do not redistribute weights here.

| Model | Revision |
|---|---|
| bigai/GS1-0.8B | `cfd8b0eb8ba39b398d3d3750468792efbbfb01cd` |
| bigai/GS1-2B | `75a6585c091abd1ebf7d6f7785f8721cb773e158` |
| bigai/GS1-4B | `4b1d01425ec498181f94ce7d5bda637e7c22a3ee` |
| Qwen/Qwen2.5-Coder-14B-Instruct | `aedcc2d42b622764e023cf882b6652e646b95671` |

The 0.8B model has a Qwen3.5 backbone with 24 layers, hybrid recurrent
mixing and segmented full attention. `gs1/model/modular_gs1.py:readout`
pools the question and option spans. `CrossAttentionDecisionHead` reads
state with a question query, combines this with decision and question vectors,
routes each option through evidence attention, and projects normalized keys
and a query to 256 dimensions for a scaled FP32 dot product. The probability
path can apply a calibrator. Unlike Qwen letter logits, this is a native
dynamic choice head. It is not a neural memory bus: our state and alternatives
are text-conditioned. Injecting untrained raw machine words in place of
contextual hidden states would be a different model experiment.

`Engine.evaluate` compiles typed questions and validates the response. Choice
returns a distribution over IDs; Noul a Boolean probability; Score is ordered.
Only Choice is necessary for control, including binary choices. Preserve
ordering explicitly and convert probabilities to log scores for transport.
Do not treat softmax confidence as a calibrated safety guarantee.

`gs1/inference/engine.py` bounds allocation, checks cancellation between
batches, and keys reusable state by tenant, checkpoint, precision, tokens,
evidence offsets, parameter identity and geometry. Shared mode and CUDA
graphs require a qualified runtime profile. Without it, reference questions
can be submitted together but are processed separately. Report request
batching separately from physical batching. Qwen's v24 provider instead
crops its longest common token prefix, subject to a numerical startup test.

Use the pinned Python implementation in-process, not an external decision API.
The upstream project pins torch 2.9.1 and Transformers 5.3.0; check compatibility
with the reference scorer before sharing a process. Published short-question
timings do not include our transport, admission or observation. No Reflex
performance measurement is implied by this audit.
