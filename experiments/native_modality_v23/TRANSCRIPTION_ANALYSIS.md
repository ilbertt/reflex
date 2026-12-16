# Where transcription breaks

[Field records](results/detail.json) · [Paired conditions](results/breakdown.json) · [Failed drafts](results/failures.json) · [Historical audit](V22_AUDIT.md)

## A name change preserves behavior

The reversible alias preserves the physical embedding, position, projection and all competitors in the softmax. On each stock backbone, 29 development sources and 24 further positions gave bitwise-identical hidden states, logits, probabilities and greedy IDs after inverse mapping. On the chosen 0.5B model, remapped conventional decoding also reproduced all 115 lab, 24 fresh and 64 historical answers exactly. This is an identity check. It requires the complete programming vocabulary.

The frozen indexed interface changes token boundaries, generation support, instruction meaning and where the new vectors enter the transformer. That untrained head solved **0/115**. The first large observed drop occurs between exact relabeling and emitting a compressed stack language through a new readout. This experiment cannot isolate the contribution of any one of those simultaneous changes. Progressive training started with programming cues on the compressed alphabet, not an exact full-language alias.

## Same laboratory, different tasks

![Functional successes by level](results/levels.png)

| Task and input | Functional | Exact sequence | Interpretation |
|---|---:|---:|---|
| T0 · copy conventional source | 115/115 | 0/115 raw | All 115 match after removing Markdown fencing and outer whitespace |
| T1 · copy numerical actions | 0/115 | 0/115 | 58 invalid, 57 without STOP |
| T2 · normalize renamed source | 115/115 | 0/115 | Preserves semantics but retains old parameter names |
| T3 · source to R4 | 16/115 | 16/115 | Selected D, seed 23 |
| T4 · R4 listing to source | 0/115 | 0/115 | 88 parse failures, 26 wrong and one runtime error |
| T5 · transform numerical program | 0/24 | 0/24 | All invalid |
| T6 · controlled intent to source | 10/115 | 0/115 | Stock baseline |
| T7 · controlled intent to R4 | 6/115 | 4/115 | Two equivalent alternatives |
| T8 · modify previous numerical program | 0/24 | 0/24 | All invalid |

T2 exposed an evaluation issue. The original positional judge expected the spelling xs and s. All outputs retained old_xs and old_s. The corrected interpreter renames only the formal arguments and their uses when there is no capture. It never replaces operator or operand choices. A negative capture test and wrong-arithmetic test passed. Rescoring changed only T2 functional decisions. The archive retains strict and corrected judgments. Raw exactness includes framing and whitespace. The released conventional judge only supports a bounded subset of Python.

T5 requests a semantic delta. T8 restates the target while supplying a previous program. Each includes four changes apiece to arithmetic, literal, reference, strict comparison direction, conditional introduction and loop body. The head did not receive dedicated edit training. These are zero-shot probes. T4 is an offline textual description of numerical input. Neither that route nor a conventional solution is part of T7.

## Loss of value binding

The primary translation output was invalid on 56 cases, wrong on 42, incorrect on an overflow case on one and correct on 16. Of the 99 failed drafts, the first different action was state or length on 40, a literal on 31, a local read or array load on 11, an operation on eight, a store on seven and a loop on two. The first prefix whose splice into the reference failed was one action long on 39 and two on 30. Insertions and incompatible suffixes can invalidate such a splice. This is a local diagnostic, not a proof of causal necessity.

| Gold field | Teacher prefix | Free, same position |
|---|---:|---:|
| State or length | 284/452 | 224/452 |
| Literal | 98/186 | 56/186 |
| Read or indexed load | 223/349 | 98/349 |
| Local assignment | 122/144 | 78/144 |
| Operator or helper | 162/376 | 129/376 |
| Conditional or close | 151/208 | 54/208 |
| Loop or break | 29/64 | 14/64 |
| Return | 129/163 | 58/163 |
| STOP | 115/115 | 42/115 |
| **Total** | **1,313/2,057** | **753/2,057** |

A missing aligned position counts as a miss. Teacher forcing and free generation use different batch lengths and floating-point reduction paths. The free comparison also propagates earlier mistakes. On the original graph arm, 2,762/3,689 teacher positions and 1,631/3,689 free positions matched the operation, including STOP. Given gold operators, 3,648/4,421 active graph fields matched. The denominators and redundancy differ between languages.

Supplying control positions alone left **16/115** correct. Supplying operations and controls gave **24/115**. Supplying operands and controls gave **23/115**. Correcting only the first wrong action gave **24/115**. These interventions follow the reference by position and may impose its stop. They do not reconstruct lexical alignment after a free insertion. They suggest both computation choice and binding matter. None reliably repaired long programs. The complete reference tapes execute correctly.

T1 is particularly informative. The selected model received 1,440 numerical-copy examples during training, compared with 7,200 translation and 2,880 intent draws. Even with true prefixes it matched only 809/2,057 symbols on T1, dropping to 54/2,057 free. On a request to copy the three-action return of ten it repeated a loop fragment until the length cap. The same value in T3 became an invalid four-action program beginning with zero and an addition. A model that can memorize training translations has not necessarily learned to preserve a new sequence of symbols.

## Depth and exposure

The new head solved 7/16 single operations, 2/16 nested expressions and 7/16 short local selections. It solved zero at every higher level. It solved 16/61 at length up to 18 and 0/54 above, 16/67 at maximum lexical distance up to 14 and 0/48 above, 9/29 with familiar dependency structure and 7/86 without. Length, lexical distance and unfamiliar structures covary. At L0 the three withheld literal returns all failed. The laboratory has no separate unseen identity class beyond the finite identity operations used for training.

All 49 test programs containing an untrained literal failed. The other 66 yielded 16 successes. The [post-lock intervention](results/factor.json) changes 13, 14 and 15 to 3, 4 and 5 in each fresh source and prompt without changing stack shape. On the original 24 goals, source, natural and controlled wording all scored zero. With familiar literals the source score rose to six, controlled wording to one, and natural wording stayed zero. All six source wins and the single controlled win matched training behavior on the overlap bank. Changing literals alone therefore demonstrated no new behavior. The diagnostic changes the goals and cannot rescue the original score.

## Vocabulary migration and retention

![Longitudinal and fixed-weight migration](results/migration.png)

Across successive progressive checkpoints the development counts were 0, 0, 1, 1, 2 and 3 out of 29. At fixed final weights, enabling 0, 10, 25, 50, 75 and 100 percent of the learned action rows yielded 0, 0, 0, 3, 5 and 6 successes for C and 0, 0, 0, 2, 7 and 16 for D on 115. Turning off rows replaces them by their original cue vectors. BOS and STOP remain learned. Essential actions can be absent from an early subset. The curve does not demonstrate a smooth transition from the full conventional vocabulary.

D translated 16 sources in R0, nine in normalized R1, zero from prefix R2 and zero from typed R3. These are changes to the supplied input format while the output stays R4. D trained on R0. They do not measure independently optimized neural generators at every rung. Direct G18 translation using A solved four. The [profile](results/profile.json) includes lengths, observed symbols, lexical and graph links, positions, tree nodes, block counts and a constructive serialization lower bound.

The 0.5B stock model solved ten laboratory intent tasks, all L5. Neither direct numerical generation nor numerical translation solved any of those ten. The matched stock counts were four on fresh goals and one on historical goals. Translating the stock model's unedited text succeeded on none of those 15 successes, a separate diagnostic confounded by fencing and source style. Translating the corresponding clean references also solved none. Conventional D retained five of ten laboratory, three of four fresh and zero of one historical successes. That is eight of fifteen across panels. The stock and adapted fresh totals of four and five conceal one loss and two gains.

## Historical and optimization limits

The [archived source audit](results/audit.json) reproduced 53 executable wrong programs, ten invalid and one incomplete. No generated tape matched its witness length. All 4,000 fit sources passed 64,000 source-to-VM comparisons and every teacher reference was legal. Outlining a square allowed two legal compiler choices on 1,519 fit examples, without an identical source receiving conflicting labels in the actual fit. Only 52/64 historical targets matched an available v21 compiler output. The new stack converter independently supports 52/64 historical reference sources. These are different tests. All 64 remain in the denominator.

The original 1.5B translator predicted 2,360/2,929 operation positions and 3,223/3,563 fields given the actual source and correct prefixes. Using W2 instead yielded 2,026 and 3,052 matches on that checkpoint. The v22 paper's teacher totals concern its direct checkpoint. The original source translation score remains zero. Source token counts spanned 16–120 during fitting and 20–73 at evaluation, with exact tokenizer round trips. No target masking or truncation defect explains the gap.

The selected D head has 253,696 trainable parameters. All 25 sampled gradient norms before clipping exceeded one, peaking at 6.76. Its final minibatch was intent, so the final loss is not a translation loss. The archived training metadata has sampled per-field sums and counts. Terminal training loss is not evidence of free generalization. The small fully trained transformer reconstructed all 128 training examples, while D reconstructed 121 and the matched graph baseline 73. The short original v22 fits reconstructed just one of 128 on their own harder data. These last comparisons change multiple factors. They do not estimate a pure model-size effect.
