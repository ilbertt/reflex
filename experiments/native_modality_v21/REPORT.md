# Reflex v21 · Can a model learn numerical programming?

**The direct controller solved 0/64 independently authored requests.** On the same 64 tasks Qwen2.5-Coder 0.5B solved two through text, 1.5B solved twelve and 7B solved 27. Increasing the numerical backbone to 1.5B also yielded zero. In contrast, the selected 0.5B head solved 145/256 generated development tasks. A supplementary wording intervention reduced that to 20/256 on the same computations. The strongest signal is dependence on the generator's way of expressing a program.

[Plan](RESEARCH_PLAN.md) · [Architecture](ARCHITECTURE.md) · [Corpus](DATASET.md) · [Metrics](results/metrics.json) · [Failures](results/failures.json) · [Evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v21-evidence)

![Exact first-program scores](results/accuracy.png)

## Protocol and interpretation

The first complete numerical proposal, including a failed first attempt, is the unit of evaluation. No retrieval, candidate ranking, examples, search or source generation entered that attempt. The model chooses elementary G18 rows, calls, edges and live typed dependencies. The runtime masks local syntax and assigns destination numbers. Any incomplete or invalid draft is a miss. The [steward](SEAL.md) verified every reference through the checked VM, two identifier layouts and a bounded conventional interpreter. A correct proposal must pass six public and 96 hidden inputs, including exact rollback on checked intermediate overflow. Twelve extra public questions are reserved for installation tests. All 34 conditions were locked before opening final results. The commitment is 4662ee7f8b1be48a27c26de0379c36d416d9f4190900512d55f44d733506d5e4.

There are 16 tasks per cohort. A uses familiar families, B combines primitives, C withholds whole control structures and D withholds families. All 64 are representable. This says nothing about how readily the decoder can discover them. The [generator](GENERATOR.md) produced 100,000 verified programs with 503 canonical control shapes and 84,630 finite behavior signatures. Fits used 1,000 or 4,000 programs per condition. The data expansion is real, but no claim follows about a model trained on the full 100,000. Filtered source and exact program overlap, behavior on a finite bank, and coarse structural similarity answer different questions.

| First program | A | B | C | D | Total |
|---|---:|---:|---:|---:|---:|
| 0.5B plain numerical, each primary seed | 0 | 0 | 0 | 0 | 0 |
| 0.5B matched random, each seed | 0 | 0 | 0 | 0 | 0 |
| 0.5B source alignment | 0 | 0 | 0 | 0 | 0 |
| 0.5B execution effects | 0 | 0 | 0 | 0 | 0 |
| 1.5B numerical | 0 | 0 | 0 | 0 | 0 |
| 0.5B text | 1 | 0 | 1 | 0 | 2 |
| 1.5B text | 5 | 5 | 2 | 0 | 12 |
| 7B text | 12 | 7 | 4 | 4 | 27 |

The 600-step development trial selected plain training with 70/256, ahead of source alignment with 26 and execution effects with six. The final 800-step fit was separate. On the held-out panel, 31/64 primary drafts lowered but all 31 failed a visible example. Eighteen had incompatible edge signatures, nine duplicate blocks, five unresolved targets and one failed to stop. Of the 31 valid graphs, 27 reused a training topology. The other four had new shapes but wrong behavior. No first success could be attributed to either memorization or invention. More samples did not rescue a single task in the four-proposal condition.

The larger numerical comparison is particularly informative. Only seven 1.5B numerical proposals lowered. Its matched text model solved 12 tasks, including two with withheld control flow, for a paired numerical deficit of 18.75 points (task bootstrap 95% interval −28.1 to −9.4, two-sided exact p=0.00049). At 0.5B the two exclusive text wins yield p=0.5. The 7B comparison is a capability diagnostic with a different model size. Seven 7B proposals hit unsupported interpreter constructs, while 30 returned incorrect results. The restricted contract can exclude reasonable text solutions. No conventional program is executed as Python or installed as a fallback.

## Where generalization breaks

![Scaling and valid graph rates](results/scaling.png)

After 800 updates, pretraining improved generated-development results for two of three seeds. The 4k dispersed pretrained fits scored 145, 108 and 8 against 11, 11 and 10 with the matched random encoder. The randomized encoder was held fixed across head seeds. All first scores on final tasks were zero. The preregistered advantage criterion failed. Task bootstrap on all-zero pairs degenerates to zero and cannot establish equivalent ability.

On C+D the high-minus-low effect was zero for both task counts across all seeds. Concentrated and dispersed 4k cells averaged 94 and 87 correct out of 256 on development, respectively. Greater diversity did not establish a functional advantage here. The axes are controlled by count and exposure, with residual differences in program length and calls documented in the [audit](DATASET.md). A higher number of valid graphs alone is a poor proxy. Seed 41 produced 46 valid held-out graphs but only eight correct development programs.

The [post-lock wording check](results/diagnostic.json) kept the original 256 development programs and cases, added an introductory sentence and replaced common terms such as “running value” with “accumulator.” For the primary seed, valid drafts dropped from 240 to 151. Correct answers fell from 145 to 20, with 125 losses and zero gains (48.8 points, paired 95% interval 42.6 to 54.7). Random initialization fell from eleven to zero. These mechanical changes are not independently adjudicated human paraphrases. The development judge also uses fewer cases than the final one. On the actual second wording, all 64 numerical drafts changed and zero became correct. Prompt shuffling also changed all 64 drafts. Sensitivity to words is clear, reliable interpretation is not.

## Execution, memory and correction

The selected head made 105 public errors on development, including 16 verified multi-block changes. Six 4k fits supplied 893 distinct task-draft failures, 261 of them valid multi-block changes spanning 133 tasks. These are actual proposals, each with a verified correction, not synthetic corruptions. Repeated tasks reduce independence. The [repair head](feedback.py) learns whole-target regeneration conditioned on observed machine effects. The transaction identifies the changed block interval. This does not train a minimal edit policy.

Twenty-one final failures were valid, differed in topology from the witness, required a multi-block reference splice and resisted up to 64 local mutations. This is a bounded eligibility test. The repair head, zeroed observations, permuted observations, deterministic one-edit baseline and sampled regeneration each repaired **0/21** and **0/64** overall. Changing observations changed 16 outputs. The training and eligible cohort sizes passed their gates. The 25% repair target and the feedback gain failed.

| Public selection | Correct | Wrong survivor | Abstained | Any correct candidate |
|---|---:|---:|---:|---:|
| Primary, up to four samples | 0 | 0 | 64 | 0 |
| Nearest executable | 0 | 0 | 64 | 0 |
| Shared search, model-free | 1 | 2 | 61 | 2 |
| Shared search, neural order | 1 | 2 | 61 | 2 |
| Additional disagreement questions | 2 | 0 | 62 | 2 |
| Additional learned-risk questions | 2 | 0 | 62 | 2 |
| Archived v20 head and its own traversal search | 7 | 1 | 56 | 7 |

Both orders used 4,096 candidates, 4,379 public calls and 14,973,395 VM steps. They solved zero on C+D. The measured total was 3.37 seconds model-free and 4.23 guided. The first success came within the 32-candidate cutoff with guidance and within 64 without it. No prespecified unfamiliar-task gain or cost improvement occurred. The common memory pool lacked a correct solution within budget on 62 requests. The older v20 arm receives an engineered traversal and a different candidate space. Its seven successes demonstrate the value of the supplied structure.

Only four graph survivors across three tasks reached the additional safety stage. Both probe policies rejected both incorrect selections and recovered one later correct candidate. The uniform policy asked seven questions and the fitted risk table asked nine. Each spent 48 extra machine predictions. This tiny denominator does not establish a learned probe advantage. These are simulated scoped acceptances. The actual guest requires user confirmation of a specific graph, worker and generation.

## Standalone and systems

Both [guest panels](results/guest.json) ran with networking disabled. The guest student was trained separately on 4,000 numerical programs. Each position has a 31-row vocabulary plus STOP. Its training dictionary omitted 21,981 target positions. All eight attempted neural drafts including setups failed validation. Six requests exhausted search and both failed prerequisites blocked the remaining two changes. Neural guidance solved **0/8**. Disabled guidance solved **2/8** through deterministic edits of stored programs. There were no incorrect installations including prerequisites in either arm. The guided arm made no installations, so its zero-error result is vacuous.

The [inventory label recording](https://github.com/ilbertt/reflex/releases/download/native-modality-v21-evidence/unguided-0.mp4) returned 21 after restart. The [changed counter](https://github.com/ilbertt/reflex/releases/download/native-modality-v21-evidence/unguided-6.mp4) saved and returned nine. Each passed all 96 hidden inputs and new-data execution with zero cold inference. Neither demonstrated a successful neural correction. The 6/8 and live correction criteria failed. Cold restoration passed for installed deterministic controls only. All 11 interrupted replacement and checkpoint cases passed, alongside 129 fixture, 57 protection and 30 context checks, 25 crash boots, 13 forced terminations, 15 retention cuts and 60 commits on recovered media. The guest remained entirely under emulation. No physical system was touched.

## Costs and reproducibility

![Time spent fitting heads and development scores](results/cost.png)

The primary 752,472-parameter head ran 800 updates in 21.33 seconds, with 11.38 seconds of cached training features and 3.01 GB peak allocated GPU memory during fitting. One batch of 64 requests took 0.624 seconds of prefill and 0.160 seconds of greedy decoding for 2,200 generated rows and 2,263 per-sequence decoder steps including stops. All four proposals consumed 8,749 steps and 0.847 seconds of decoding. These are amortized batched measurements. One-proposal text generation took 19.88, 16.97 and 25.62 seconds for the three sizes. Different lengths, batching and overlapping jobs preclude attributing timing entirely to size.

One secure A40 with 55 GB of temporary disk cost about US$0.18335 by observed balance change under the US$1.50 cap. Boat used included credits only. The [repeat](results/repeat.json) on a fresh public checkout at d8cdf1e reloaded the adapter and repeated the primary 800-step fit. The same GPU, cache and seed produced the identical adapter digest and all four action tapes on 64/64 tasks in both trials. This is same-device repeatability. The full sweep was not retrained. The [clean checkout receipt](https://github.com/ilbertt/reflex/releases/download/native-modality-v21-evidence/clean-checkout-verification.json) covers separate CPU regeneration, archived GPU scoring, fresh resident fitting, emulation and system regression.

## Research conclusions

1. **New numerical algorithms.** No correct new direct program appeared. Four valid unseen shapes still produced incorrect answers.
2. **Pretrained transfer.** The pretrained head learned the generated task distribution. No reproducible held-out advantage over random features emerged.
3. **Diversity.** Wider structural exposure did not improve held-out functional accuracy at matched exposure. All conditions were at the floor.
4. **Self-correction.** The model reacts to observations but rescued no eligible failures.
5. **Removing neural guidance.** No correct held-out functionality disappeared in matched search. The unguided guest completed two more requests.
6. **Engineering contribution.** Deterministic allocation, validation, memory and editing account for all demonstrated guest functionality here. V20's prescribed traversal remains stronger on this panel.
7. **Independent useful work.** The machine reused two deterministic computations after restart. The evidence does not establish reliable independent neural programming.
8. **Largest obstacle.** The readout binds tightly to generated wording and frequently fails to coordinate whole graphs. The 1.5B text gap also shows that some available programming ability fails to cross the numerical interface.

For v22, cross independently authored wording with held-out graph structure while holding the underlying computation and tests fixed within pairs. Measure both conventional and numerical programs from the same backbone. Contrast frozen features with a small trainable interface aligned to code and execution. Include oracle-prefix diagnostics to separate intent recognition, structural planning and operand errors. Keep first-proposal correctness primary. Broader search would confound that question.
