# Reflex v17 · can a coding model emit executable rows?

**The decoder learned sequences. Reliable transfer to unseen algorithms did not follow.** The 0.5B pilot regenerated all four training programs, including stop. Every native greedy condition scored **0/20** on ten new algorithm families. A sampled 0.5B program solved one request after execution feedback. It survived 4,096 additional randomized checks and failed a signed boundary case. The unadapted 7B text diagnostic solved 14/20. Neither low-rank updates nor the tested distillation objective closed that gap.

[Protocol](ARCHITECTURE.md) · [Full measures](results/metrics.json) · [Boundary witness](results/stress.json) · [Try the machine](README.md) · [Evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v17-evidence)

## What failed in v16

We independently executed every historical scan tuple on the original cases (61,440 trials). Only ten of 16 requests were reachable. Even among those, the 7B mean-vector centroid readout ranked the first successful tuple at a median position of 114.5 out of 120, best 9 and worst 119. Its first choice had the right filter on **0/10**, reduction on 2/10, transform on 3/10 and state on 7/10, counting any semantically equivalent attribute. Supplying the right filter alone recovered two first choices. Repairing both filter and reduction rescued three first choices and four top-eight pools. Repairing all three non-state attributes rescued seven and ten respectively. These are privileged upper bounds.

The earlier compiler prescribed loops, registers and termination. That experiment could measure poor joint selection and incomplete coverage. It could not measure learned instruction boundaries, pointers or branch targets. The old 15/16 teacher score was a different task set. This motivated sequence-level generation from token-level request residuals with direct control over each R16 word.

## Training and scope

The [corpus audit](corpus/README.md) accepted 147 paired requests after **6,321** case checks. The 111 training requests cover 32 distinct numerical programs and 28 opcode sequences. Fifteen historical 7B texts were paired by task semantics with independently written numerical witnesses. The paired programs were checked in a bounded text interpreter and the R16 machine against separate reference behavior. This is a conversion by verified semantic correspondence, without a general source compiler. The remaining training pairs came from deterministic generators. The archive includes typed fields, program rows, block boundaries, call and branch relationships, a visible execution trace per pair and test results. Train, development and test sets are disjoint by family and operand-erased opcode sequence. Subexpressions and register conventions can recur. The ten wording probes deliberately reuse familiar algorithms.

A pretrained request is cached one vector per token before Qwen's final block. A shifted native row embedding enters that block alongside the prompt. A 128-channel recurrent readout predicts the operation and points into three field vocabularies. Role masks limit registers, branch indices, literal values and array kinds. They cannot ensure liveness, a correct algorithm or a reachable exit. The numerical head can emit up to 40 rows, a narrower limit than the 96-row VM. The optional rank-eight updates affect query, value, output and MLP down projections in the final block. The distillation arm also aligns row states to relative spans in the verified offline source and trains an auxiliary source readout. A privileged reference-source probe runs only after free generation. See [training and reload details](train/README.md).

The final checkpoint rule was 180 updates at batch 12, seed 17. Structured and LoRA were repeated at 37. The same training IDs and seeded batch draws were used across matched conditions. Text adapters receive the same paired source targets through the standard text head. Their prompt includes the Python signature contract. The text interpreter is a restricted diagnostic and can reject programs valid in general Python. Both pretrained sizes used a single A40. No new teacher corpus was purchased or generated for training. The small pilot reached 4/4 exact free outputs in 5.76 seconds. Parameter-delta checks, a separate adapter reload, CPU causal tests and hooks that reject token decoding, generate calls and vocabulary projection protect the numerical boundary. Recorded native rollout counts for those operations were zero. Files containing text serve offline diagnostics only.

## Functional outcomes

For each request, require the right return, persistent state and unchanged input on **all 40 hidden cases**. The first three separate cases provide visible feedback only. A raw first choice can be wrong or invalid. Guarded counts use up to four proposals and select the first consistent survivor. Every rejected request remains in the denominator. The unadapted text controls and portable guest produce one proposal each. A request solved by either phrasing does not establish family-wide success.

| Seed 17 | First correct /20 | Valid numerical programs | Feedback correct / wrong / abstained | Familiar wording first /10 |
|---|---:|---:|---:|---:|
| v16 7B centroid scan | 0 | 20 | 0 / 0 / 20 | 0 |
| Lexical retrieval of training programs | 0 | 20 | 0 / 0 / 20 | 1 |
| 0.5B vocabulary only | 0 | 18 | 1 / 0 / 19 | 2 |
| 0.5B structured | 0 | 19 | 0 / 0 / 20 | 3 |
| 0.5B structured + LoRA | 0 | 20 | 0 / 0 / 20 | 0 |
| 0.5B LoRA + distillation | 0 | 18 | 0 / 0 / 20 | 4 |
| 7B vocabulary only | 0 | 18 | 0 / 0 / 20 | 0 |
| 7B structured | 0 | 18 | 0 / 0 / 20 | 5 |
| 7B structured + LoRA | 0 | 20 | 0 / 0 / 20 | 3 |
| 7B LoRA + distillation | 0 | 17 | 0 / 0 / 20 | 5 |
| Portable task-only student | 0 | 15 | 0 / 0 / 20 | 2 |
| 0.5B unadapted text | 0 | — | 0 / 0 / 20 | 0 |
| 0.5B adapted text | 2 | — | 4 / 0 / 16 | 8 |
| 7B unadapted text | 14 | — | 14 / 1 / 5 | 10 |
| 7B adapted text | 7 | — | 8 / 1 / 11 | 10 |

All four second-seed numerical arms scored 0/20 both greedy and after feedback. Familiar wording results at seed 37 were 4/10 for each small arm and 2/10 for each large arm. At seed 17, adapting 7B text reduced its first-choice score by seven. The smaller model gained two. Narrow paired fine-tuning itself can damage generalization. Raw text uses high-level operations unavailable as single VM rows. None of these comparisons establishes an inherent limit of numerical representations.

### Error decomposition

Using the correct preceding numerical rows, the following are counts on 220 active rows. Binding tests give the model the correct local opcode and score the 482 meaningful fields only. Validity is syntactic. Block substitution replaces one aligned reference block at a time in a complete reference program and reruns the hidden cases from initial state. Unvisited rows can therefore be harmless.

| 7B, seed 17 | Opcode /220 | Operands /482 | Entire row /220 | Memory /48 | Branch /48 | Calls /2 | Literal /20 | Functional block substitutions /100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vocabulary | 139 | 278 | 93 | 34 | 10 | 0 | 15 | 24 |
| Structured | 144 | 328 | 93 | 40 | 10 | 0 | 17 | 21 |
| LoRA | 146 | 322 | 95 | 39 | 11 | 0 | 17 | 19 |
| Distilled | 146 | 329 | 91 | 37 | 11 | 0 | 18 | 21 |

For the distilled model, 209/220 local rows were syntactically valid, 19/100 blocks matched exactly and 20/20 reference endings predicted stop. Its 17 valid free programs comprised 16 incorrect behaviors and one exhausted budget. The other three failed validation. Correct stop at a known ending gives no assurance that the generated length is right. Only two function-target instances were available, so function-reference estimates are especially weak.

**Controlled interventions.** We built new static candidate tapes from reference-aligned positions and restarted the VM for every case. No reference action was injected into a divergent live machine. For 7B distillation, correct prefixes plus reference length solved zero. Supplying gold operands with predicted operations solved zero. Gold operations with predicted bindings solved two. Adding correct memory references left two. Adding correct jump and call targets instead reached three. Gold flow rows alone rescued one. Providing all opcodes and complete control-flow rows reached four. The privileged source projection achieved only 61 exact rows and zero complete algorithms, compared with 91 rows for the task-only reference-prefix prediction. Relative source order is a weak correspondence for reordered loops and calls. The experiment cannot disentangle insufficient data from alignment, optimization and representation limits. It does show that a stopping fix or additional memory hints alone would leave most failures.

### What the single success means

The third sampled 0.5B vocabulary candidate for the persistent count request passed three public examples, then 40 hidden cases. It increments the previous state once per item via a loop. The 14 emitted rows were absent from training and differ from the five-row reference. Only one phrasing worked. It was generated without a text intermediate, before deterministic repair. The bounded follow-up in [stress.json](results/stress.json) found 4,096 further matches over lists of length 0–64 and elements in ±10,000. With state 0 and the single value −2,147,483,648, an unused subtraction overflowed. The candidate trapped and the reference returned 1. This is a real multi-block success on the panel, not general equivalence or reliable transfer.

**Interaction.** The four-proposal test uses answer-driven rejection. The 0.5B vocabulary arm needed 24 answers and 86 candidate checks across the panel. Mixing two sampled and two retrieved programs lost its sole success. A separate [bounded numerical edit study](repair.py) permits three rounds, up to 128 edits and the same three examples. Pure retrieval plus edits solved zero. The 7B distillation plus memory arm solved 2/20 after 2,415 edits and 6,957 visible executions. One successful seed came from memory. The other came from free generation. Only grid area and persistent count appeared among any edit successes. This is deterministic repair with supplied feedback. There is no trained feedback policy and no matched 128-edit text arm.

## Time, cost and deployment

The 7B structured decoder trained 1,224,470 parameters in 5.19 s at 416 examples/s. LoRA added 327,680 parameters and took 6.05 s at 357 examples/s. Distillation used 1,683,478 decoder-side parameters plus LoRA, 7.25 s at 298 examples/s. Peak allocated memory was at most 16.85 GB across 7B arms. Seed-17 free numerical rollout for 144 trajectories took 1.11–1.37 s from cached prompts. Matched text took 13.89 s including prefill. These are different timing scopes. The smaller structured decoder used 536,342 parameters, with 82,944 additional LoRA parameters when enabled. The compact guest fit had 459,142 parameters, 600 updates and 5.24 s training time. Account charges and pending billing are recorded privately.

The [guest](guest/README.md) has its own directly supervised model. The pretrained adapters run on the research host only. All 147 numerical sequences matched across the portable C decoder and GPU export. The student solved 111/111 training requests and 0/20 new algorithm requests. On the fixed fresh wording trials, both modification attempts failed. Both exposed invalid programs or contradictions and retained no wrong installation. The known-prompt control produced a sum, then a loop with a square subroutine, kept the data through forced shutdown, and updated to 90 after a new input with no inference. Generation took 3.09 and 1.90 ms on emulated x86. Validation took 0.139 and 0.014 ms. The two successful maximum phrasings were also demonstrated separately after scoring. The operator chose the column binding.

The [synthetic hardware layer](DEVICES.md) constructed controllers using numerical descriptors with a fixed transaction order. Reference and deterministic synthesis each passed 20/20 episodes, including four unseen configurations. Neural slot selection hit 4/28 held-out fields and zero complete held-out controllers. All 106 invalid operations were rejected safely and all four timeout recoveries passed. Retention reproduced 60 trajectories including failures. No neural controller was deployed. The ATA, display, input, interrupt and memory protection bootstrap remains trusted.

The v17 build retained all eight v15 panel counts, 129 fixture checks, 57 production checks, 30 worker-context checks, 25 disk boots and 13 forced terminations. The new installed-program control passed eleven additional integrity and recovery checks. Emulation only. No physical deployment.

**Next experiment.** Learn symbolic block and function references before absolute row addresses, use explicit def-use edges and align teacher operations to execution traces. Hold out entire graph families again. Require the candidate to pass independent overflow and mutation probes before installation. Compare against frozen and text controls at equal generation and correction budgets. The evidence supports improving the supervision and search space before increasing model size.
