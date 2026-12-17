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

## Exploratory Mac CPU · 17 December 2026

Native reference, FP32, two PyTorch threads, M3 Pro. Neither CUDA nor
emulation of GPU performance. Pinned file `model.safetensors` is 3317936704
bytes (`50f012dbbb44ace968e715a70a0af9aba4931620dfa94d89e517984ffbaca2a0`).
Engine checkpoint identity `52baaf3922701e3d9ef922c8cce6fef86e2855910d550368767d9a6403cdb4dc`.
Initial engine load 2.872 s excludes imports, download and external SHA check.
Two opposed worker requests selected dispatch then 202 and dispatch then 201.
Their four calls took 3104, 2390, 2332 and 2281 ms, not enough samples
for a speed claim. Process maximum resident set reported 2564980736 bytes.

A separate process served authenticated numerical choices over a private
loopback tunnel to Boat. Two timer deliveries drove real R16 grants on worker
202 (5→9→13, worker 201 unchanged). The host supplied the objective,
subscription and two jobs; the model chose the operation and target each time.
The next user request selected allocate and five writes of 47 before the
90-second turn deadline. Finish probabilities after a write ranged from
0.062 to 0.176, despite 47 already being in the draft. No commit.
During this pilot the scorer was shared with B; wall time includes queueing.
Do not interpret the service/round-trip difference as isolated network cost.

The separate `guest.stop_probe` is exploratory: same human request on a
fresh guest without the two preloaded workers or objective, and a binary
completion question before subsequent operations. A different initial state
and service load are confounds. Do not pool it with the original attempt.
It selected allocation (0.526) and then finish (0.817) without a write.
With simulated consent the cold result was 0, not 47. This is a failed
objective, not an acceptable alternative response.

## Boat-native reference follow-up

The same immutable data and upstream revision ran directly on a four-vCPU
Boat machine, two PyTorch threads and the standard CPU build. Native
checkpoint identity matched. Initial engine load took 8.073 s, separate
from data transfer and the external weight hash. Both opposed worker
requests again selected dispatch and the named worker. Individual calls
took 7339, 4028, 5220 and 4812 ms. Neither these four samples nor the
earlier CPU run constitute a matched Qwen or GPU comparison.

## Boat scaling · source `a261b4c`

In-process reference engine, FP32, two CPU threads. Load 5.809 seconds,
peak process RSS 2,779,576 KiB (not GPU memory). One warm-up, then ten
timed submissions per cell. The extended context adds 40 repetitions of
an irrelevant statement. Times are median / nearest-rank p95 milliseconds,
including all four replies in a joint submission. No measured prefix hits.

| Alternatives | Padding | Tokens, single / joint | Single ms | Four questions ms |
|---:|---:|---:|---:|---:|
| 2 | 0 | 59 / 170 | 989 / 1156 | 3541 / 4145 |
| 2 | 40 | 299 / 410 | 2474 / 2640 | 10776 / 11475 |
| 8 | 0 | 113 / 386 | 1441 / 1529 | 5558 / 5861 |
| 8 | 40 | 353 / 626 | 2930 / 3229 | 13032 / 21081 |
| 16 | 0 | 197–198 / 722–723 | 3411 / 4135 | 12696 / 17020 |
| 16 | 40 | 437–438 / 962–963 | 5274 / 5830 | 21683 / 26318 |

`bench_report.py` regrades choices and confidence from `boat-benchmark.jsonl`.
120 retained submissions, 300/300 correct replies, mean squared confidence
error ≈0.001461, maximum cell mean 0.008343. The four questions repeat the
same target. For two options, reversal and target order even put the right
answer in the same position each time. This is a latency workload, **not**
evidence of reliable calibration on machine actions. Reference-mode joint
submission is not a single fused model pass. No GS1-2B/4B or GPU timing
is inferred from these numbers.
