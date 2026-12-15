# Reflex v22 · Transferring programming intelligence

**The tested interface did not transfer useful programming ability.** On 64 independently worded goals, Qwen2.5-Coder 1.5B solved 18 conventionally and zero through the adapted numerical interface. Sixty-one numerical proposals were executable. Every one failed a public example. Providing the correct conventional program still yielded zero successes. Supplying the operations and non-producer fields let the model solve 19 tasks by binding live operands.

[Transfer analysis](TRANSFER_ANALYSIS.md) · [Preregistration](RESEARCH_PLAN.md) · [Corpus audit](DATASET.md) · [Architecture](ARCHITECTURE.md) · [Measurements](results/metrics.json) · [Evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v22-evidence)

![First successes on the same goals across request styles](results/wording.png)

## Independent gates

| Gate | Decision | Evidence |
|---|---|---|
| Diagnostics | Passed within the tested domain | Every goal has a checked witness. R1 and R2 have identical coverage. The exposure crossover supports all 32 A/B goals. Some contrasts are at the floor. |
| Direct numerical intelligence | Failed | 0/64 vs the 13 required, no successful new structures or families, no functional advantage over random initialization or retrieval. |
| Transfer | Failed | 0/18 retained, against a 50% target. Frozen and adapted direct heads both scored zero. |
| Language robustness | Undefined for the primary arm | No successes on canonical requests. The supplementary longer 4k fit retained 0/2 on natural wording. No evidence for 70% retention. |
| Standalone | Failed | 0/8 correct vs four required. No incorrect installations. Nothing new was installed to test reuse. |

The primary evaluation used the human request and fixed typed interface only. A single greedy draft counted even if it ended early. Neither a reference, a retrieved graph, a generated conventional program nor a second sample could replace it. The evidence contains 126 locked method-by-wording and control records, each covering 64 tasks. These remain 64 underlying goals. The public decision file SHA-256 is 60868e5d2e1bd346aa50e2002dd2d23c787c96fde1ae16da4d87551892b72048. Privileged input arrived only after this lock.

## Wording and structure

Each tuple gives exact first successes for canonical W0, transformed W1, independently authored W2 and conversational W3, respectively. All four requests share the same six public and 96 hidden cases. A is familiar, B combines primitives, C holds out four flow shapes, and D holds out new families. [The complete matrix](results/metrics.json) includes every individual seed, all structural subsets and public-survivor statistics.

| Condition | A /16 | B /16 | C /16 | D /16 |
|---|---|---|---|---|
| Stock 1.5B text | 7, 4, 9, 4 | 6, 4, 2, 3 | 2, 1, 2, 0 | 10, 9, 5, 6 |
| 1.5B text after direct numerical training | 8, 2, 8, 2 | 7, 4, 1, 1 | 1, 1, 1, 1 | 9, 9, 6, 6 |
| 1.5B text after mixed training | 10, 4, 1, 2 | 7, 3, 5, 2 | 3, 2, 1, 1 | 9, 8, 0, 4 |
| 1.5B text after progressive training | 8, 3, 4, 3 | 9, 2, 0, 4 | 2, 2, 3, 2 | 8, 8, 2, 4 |
| 1.5B text after text-only training | 6, 5, 3, 1 | 10, 4, 2, 2 | 1, 2, 1, 1 | 8, 7, 0, 6 |
| Stock 7B text | 14, 16, 12, 9 | 11, 13, 11, 10 | 11, 12, 7, 7 | 10, 8, 8, 10 |
| 4k numerical, 2,048 updates | 2, 0, 0, 0 | 0, 0, 0, 0 | 0, 0, 0, 0 | 0, 0, 0, 0 |
| Every other free numerical condition | 0, 0, 0, 0 | 0, 0, 0, 0 | 0, 0, 0, 0 | 0, 0, 0, 0 |

H1 is measurable for validity. The primary head produced 38, 44, 61 and 47 valid graphs. The functional floor prevents estimating a canonical-to-natural retention ratio. Changing the request altered the output on 30 of 32 paired semantic changes. Shuffling prompts changed 61 drafts. Neither intervention produced a correct independent solution. Responsiveness to wording alone is weak evidence of semantic grounding.

The left and right training subsets had identical family counts. Operation total variation was 0.002965. In each, exactly eight A and eight B goals were exposed to 64 training programs with matching control flow. Their counterparts saw none. Every paired seen and withheld functional contrast was zero. This does not support equivalence. Variation in difficulty across tasks cannot explain a within-goal difference, but very few successful outcomes limit power.

## Numerical adaptation and capability loss

The v21 external head, the numerical interface with zero transformer deltas, and the adapted interface produced 39, 35 and 61 valid W2 proposals, respectively. All scored zero. Zeroing internal updates left the new head and budget unchanged. That contrast supports an effect on validity in this seed, with no established accuracy improvement. The matched R1 arm lowered 43 versus R2's 61. Random operation initialization lowered 64 versus semantic initialization's 61. Removing the local opcode-order mask left 61 valid drafts. Neither representation established a functional advantage. [Representation counts](results/roundtrip.json) favor R2 for fewer predicted fields and lower field entropy.

Conventional W2 scores were 18 before training, 16 after direct training, eight after mixed training, nine after progressive training and six after text-only adaptation to the generated corpus. Direct adaptation lost two stock successes with none gained (exact paired p=0.5). Mixed training lost eleven and gained one, progressive lost ten and gained one, and text-only lost fourteen and gained two. These secondary changes are descriptive. Overfitting to the paired distribution, lexical mismatch and output contract adherence can all affect text scores. Eleven stock 1.5B public attempts were unsupported. Seven-billion-parameter text solved 38/64. It is a capability check, not a matched numerical comparison.

All three primary seeds scored zero. W2 validity varied from 61 to 58 to nine. The three random encoders produced 15, 13 and 33 valid drafts. Progressive training produced no valid W2 programs at any seed. The pretraining, progressive and retrieval functional contrasts pooled by task are zero. Empirical bootstrap intervals collapse to zero at this floor. They do not bound future differences.

![Direct objective and pre-clipping norms](results/learning.png)

### Data quantity and language

The 512-step 32-example schedule consumed 16,384 draws. The 4k, 16k and concentrated cells saw all their distinct programs. The four-wording trial encountered 11,075 program-form pairs, with the same draw count. The independently rendered supplement changed two forms for 1,545 training items. Neither wider exposure nor additional forms yielded a W2 success. At 2,048 updates both long fits consumed 65,536 draws, using 4,000 vs 64,000 distinct programs with 503 control shapes in both. The smaller bank produced the only two W0 successes, a thresholded positive sum with and without saving state. Neither reproduced a training dependency graph. Both used familiar traversal structure. The larger bank lowered 63 W2 drafts but solved zero.

The primary model failed even the 128 training examples sampled for correction. This subset overrepresents uncommon topologies because of the sampling procedure. It cannot estimate accuracy on the full training set. It matters diagnostically because the experiment does not establish reliable acquisition of the target language before testing generalization.

## What happened to v21 seed 41?

![V21 checkpoint reproduction](results/stability.png)

The three original adapter digests reproduced exactly on one A40. At 100, 200, 400, 600 and 800 updates, first successes on 256 generated v21 development items were 0/1/16/95/145 for seed 21, 0/2/10/54/108 for 31 and 0/0/1/4/8 for 41. No earlier recorded checkpoint rescues seed 41. It produced 245 valid programs and 255 distinct drafts. Its final first-state effective rank was 15.11 vs 12.57 for seed 21. Neither a single repeated draft nor a low first-state rank explains the deficit. Gradient norms in the last sampled windows averaged 0.577 vs 0.382, with no clipping in either window. Seed 41 remained behind in training loss and functional learning. The evidence shows optimization sensitivity, without isolating the causal parameter. These separate v21 trajectories use the original generated development judge. They are never pooled with v22. [Traces](results/stability.json)

## Secondary checks

Among 144 actual training and development attempts, 100 were executable public misses. Just one had a verified correction in the first 64 numerical edits. That is inadequate learned repair supervision. On the final panel, regeneration, deterministic edits, learned local edits and shuffled-observation edits each recovered zero, including zero of 20 strict multi-block failures. The latter differed in topology, required a reference splice affecting multiple blocks and had no rescue among those 64 local alternatives. No global impossibility follows.

On W2 the two shared search orders each tried 4,096 candidates with 4,245 public executions. Each had two wrong survivors, 62 abstentions and zero correct candidates anywhere in budget. The measured replay took 4.80 seconds model-free and 5.99 guided, with the slowest request below 0.20 seconds including amortized scoring. No ordering can recover a solution missing from the pool. Numerical intelligence removal therefore cost no observed free or search successes on W2. [Search costs](results/cost.json)

The standalone student made one on-machine neural proposal per request without edits or retrieval. Only two passed lowering. They passed five and zero of nine visible checks, and 37 and three of 96 hidden tests. Every request was rejected. Empty workspaces survived cold boot with no further inference. This is not a successful installed-application demonstration. The separate historical controls retained storage, rollback, protection and concurrency, including 11 interrupted edits, 25 disk boots, 13 forced terminations and 60 commits on recovered copies. See [attempts](results/guest.json).

## Infrastructure and verification

One secure A40 with 55 GB temporary storage cost approximately US$0.70 by prepaid balance change, below US$1.50. Boat used included credits only. The primary head and adapters contained 2,521,898 trainable parameters. Measured primary training was 51.56 seconds with a 5.75 GB allocated GPU peak. On W2, 1,354 rows took 1,418 sequence steps including stops, 0.141 seconds of prompt features and 0.926 seconds of batched decoding. The 1.5B stock text batch took 19.42 seconds and 7B took 22.60 seconds. Text decoding length, batching, memory pressure and some overlapping jobs make these descriptive measurements. This is not an equal-FLOP comparison.

The fresh GPU checkout at 677f5f3 reproduced all 64 primary W2 tapes, intents and stop decisions by both reload and refit. The selected adapter digest also matched. This uses the same device, cache and seed. Host model rescoring in the separate [public checkout receipt](https://github.com/ilbertt/reflex/releases/download/native-modality-v22-evidence/clean-checkout-verification.json) uses archived GPU outputs. It independently regenerates the data, execution judgments, student, boot media and disconnected trials. [Progress and retries](PROGRESS.md) · [Delegation](DELEGATION.md)

## Answers and v23 decision

1. **Understanding.** Textual ability and occasional canonical successes do not establish robust numerical grounding. All natural first proposals failed.
2. **Algorithm construction.** The model chooses real operations and control, but did not construct a working new algorithm on this panel.
3. **Translation.** Even correct conventional solutions yielded zero working numerical translations.
4. **Adaptation.** Updating the final two transformer blocks improved validity in one matched comparison. It did not improve functional intelligence.
5. **Representation.** R2 required fewer fields and yielded more valid W2 graphs in the matched comparison. Neither format won on primary correctness.
6. **Scaling.** No improvement in natural-request accuracy appeared through 64k distinct programs at the tested budgets.
7. **Neural contribution.** Removing guidance eliminated no correct W2 solutions in matched search. The two longer-run canonical successes depended on learned predictions.
8. **Distance to the vision.** Reflex can execute and protect a wide range of computations. Reliable autonomous numerical programming is still unproven.
9. **One next experiment.** Isolate numerical transcription on a small, depth-stratified set of verified source programs. Require near-perfect reconstruction of the training subset before comparing unseen programs. Randomly supply operation identities, producer bindings, both or neither while holding topology, task and judge fixed. This would separate failures to learn the action language from failures to bind values. Do not spend the next milestone on more search or larger datasets without that result.
