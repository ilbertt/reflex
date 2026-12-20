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

## Same-GPU pilot · 18 December 2026

Both pinned models loaded sequentially on one NVIDIA A40. This is the
preregistered **in-process synthetic label workload**, not a neural
controller solving a guest objective. No wide-area connection, guest or
deliberation was included in the decision timings.

Qwen loaded in 14.76 s, allocated 29.54 GB at load and peaked at 29.68
GB (decimal, PyTorch allocation, not total device usage). Its prefix
numerics check passed with maximum absolute difference zero. Across 12
cells its median submission times ranged from about 66 to 97 ms;
it selected all 300 recorded labels correctly.
In every four-question submission, the inputs are identical. Qwen's
serial provider can return cached scores for the last three requests;
this measures neither four independent forwards nor general batch throughput.

GS1 first failed before scoring because the Hub resolver requested three
unstaged Python files. The retry loaded the pinned data directory through
the installed upstream engine (8.43 s; 3.33 GB allocated at load). The
runtime reported fallback to the PyTorch implementation rather than its
optional fast path. For a single short two-option choice, the ten retained
samples gave median/p95 **1091/1289 ms** for GS1 versus **66/88 ms** for
Qwen, with both correct on all ten. The comparable extended-context
single medians were **1305 vs 68 ms**. Thus GS1 used less memory at load
but did not improve latency on these configurations. These observations
do not establish an architectural speed ranking, realistic accuracy or
hybrid benefit.

The 300-second GS1 retry retained **8/12 cells** (2 or 8 alternatives);
none of the 16-alternative cells finished. No final peak-allocation sample
was written. Both providers answered all **200/200** matched labels
correctly. Qwen's median was lower in every matched cell. Low-cost
diagnostic commands overlapped portions of the GS1 run; the single pilot
is not an isolated timing replication.

Download the two JSONL assets from `native-modality-v26-gpu-pilot-evidence`.
Verify against [the digest manifest and per-cell scores](results/gpu-pilot.json)
and run from the repo root:

```bash
python3 -m experiments.native_modality_v26.bench_report gpu-q-257c873b843d.jsonl
python3 -m experiments.native_modality_v26.bench_report gpu-gs-6115ad46c429.jsonl --partial-gpu
```

The partial flag does not impute failed cells or pretend that memory
sampled at load was the maximum throughout execution.

## Reactive decisions · 20 December 2026

The two pinned checkpoints fit concurrently on a single A40. A joint
snapshot showed 32,100 MiB used (not a peak); Qwen and GS1 loaded in
12.73 and 8.71 seconds respectively. The numerical head used its PyTorch
fallback, and Qwen's prefix check passed. The Qwen runtime also warned
that sliding-window attention was not implemented for SDPA. Use the
recorded runtime, not this observation, to qualify another configuration.

For these simulated events Qwen completed 160 decisions, with nonzero
prefix reuse on every call. GS1 completed 157 in reference mode with
zero prefix hits. Service median/p95 was 75/95 ms for Qwen versus
271/285 ms for GS1. End-to-end it was 640/960 ms versus 850/1,255 ms.
This includes an official remote command per decision and a short-lived
loopback client, **not** a persistent WAN socket. The model processes
stayed loaded. The median differences between paired client and service
times were 563 and 575 ms, respectively. Do not equate this overhead
with network propagation or extrapolate from the earlier label pilot:
the prompts, cache state, CPU thread limits and launch method differ.

No expected effects, partner cases or upcoming event lists were sent to
the services. The orchestrator supplied the current conditioning and menu
to `Scorer.choose`, or a single objective to `Conversation.answer`. Only
the latter returns inert text. All scored effects came from `reactive`
in `evaluate.py` at `c374449`; the orchestrator wrote each case on return.
The [frozen judge](panel/judge.py) grades the whole sequence by event.
