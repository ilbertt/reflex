# Where competence was lost

The preregistered endpoint used **one independently authored W2 request for each of 64 goals**. The stock Qwen2.5-Coder 1.5B solved 18 with conventional code. The same pretrained backbone with the direct numerical interface solved none. The 18 exceed the minimum denominator of 16. Direct retention was **0/18**, below the 50% target. The numeric-minus-text difference was −28.13 percentage points, with paired task bootstrap interval −40.63 to −17.19 and exact two-sided sign p=0.00000763. This statement concerns the tested training and interface, rather than a bound on computation without text.

![Privileged ladder](results/ladder.png)

## Ladder

| Input and requested output | Fully correct | Interpretation |
|---|---:|---|
| A · Request to conventional source | 18/64 | Stock matched model. Seven of the successes were on C or D. |
| B · Request to numerical graph | 0/64 | 61 drafts lowered, none passed six public checks. |
| C · Correct source to numerical graph | 0/64 | A translation-specific fit lowered 53. Giving the same source to the direct checkpoint lowered 26, also zero correct. |
| D · Request to typed behavioral relation | 1/64 | 437/1,024 individual fields matched. This is specification accuracy, outside execution scoring. |
| E · Correct relation to numerical graph | 0/64 | 27 lowered. Predicted relations at the same interface yielded zero valid graphs. |
| F · Correct abstract plan, free computations and bindings | 0/64 | 51 valid. Placement of control rows alone did not rescue a task. |
| G · Correct operations and non-producer fields, free producer bindings | 19/64 | 60 valid. Nine A, eight B, two C and zero D. Seven of the 19 were stock text successes. |
| H · Complete numerical graph to execution | 64/64 | Both numeric encodings and alternate names executed correctly. |

The correct plan intervention supplies length, block layout, parameter rows, branch structure and outgoing argument positions. It leaves values and ordinary computation choices to the model. G additionally fixes all opcodes, effects, constants and non-producer fields. Its gain **cannot isolate opcode selection alone**. Even with this privilege, 45 programs still failed. R1 achieved 22/64 on G and the progressive R2 checkpoint 21/64. None of the three solved F. The correct graph never entered free generation or any installation decision.

The behavioral relation classifies output and resulting state on eight fixed numerical anchor inputs. These anchors were disjoint from all public and hidden host cases. Although the 64 quantized signatures were distinct, they are a partial specification. Many programs outside the panel could share an input/output relation. D failure can reflect difficulty executing mentally, grounding the request, or predicting a lossy target. E failure also reflects the specialized relation decoder. The ladder does not vary only one factor between all rows. See [per-task outputs](results/transfer.json), [same-checkpoint checks](results/additional.json) and [program provenance](results/provenance.json).

## Full contingency

Rows encode conventional success and numerical translation success. Columns encode direct and post-feedback success. The post-feedback definition retains direct successes and otherwise checks one learned local correction. Translation here uses its dedicated checkpoint on the same backbone. No other wording increases the denominator.

| Text / translation | Direct no, feedback no | Direct no, feedback yes | Direct yes, feedback no | Direct yes, feedback yes |
|---|---:|---:|---:|---:|
| No / no | 46 | 0 | 0 | 0 |
| No / yes | 0 | 0 | 0 | 0 |
| Yes / no | 18 | 0 | 0 | 0 |
| Yes / yes | 0 | 0 | 0 | 0 |

For a stricter check with identical checkpoint weights, conventional decoding through the direct-adapted model solved 16. Direct generation and numerical translation through that checkpoint each solved zero. The progressive checkpoint solved nine conventionally and zero on either numerical input. There is no primary numerical-only success or demonstrated transfer. Across supplementary conditions the long 4k canonical arm had one success on a goal missed conventionally on W0. Its paired version also succeeded. These use the same familiar scan structure and differ in a state effect. Neither solution was an exact training graph or dependency match. Neither generalized to W2.

## Prefix and observation interventions

Teacher forcing on the main model gave 2,045/2,929 operation positions including STOP and 3,101/3,563 supervised fields when the operation was known. On overlapping positions in unforced tapes, just 358/1,282 operations and 274/693 producer inputs agreed. Denominators differ because the predicted tapes have different lengths and layouts. These are descriptive alignments, not causal success rates.

Using the numerical reference suffix, the first failing prefix was four rows long on 44 goals, five on four, six on 14 and seven on two. The first failing hybrid was executable but wrong on 52 and invalid on 12. All 61 valid free drafts had a behavior-changing hybrid. One request asked for the first reading above three with a fallback search for a negative. On [1, 5, 0, −2, 2] with state 3, the program returned 1 instead of 5. The first behavior-changing prefix was four rows long. Hybrid boundaries can invalidate equivalent solutions, so this is not a minimality proof. [Failure records](results/failures.json) preserve the emitted actions.

At aligned positions, independently restoring constants, opcodes, state rows, targets, topology, producers or edge arguments restored zero. Keeping the original length frequently prevents repair. This explains why the online oracle G and the post-hoc substitutions answer different questions. Removing the opcode-order mask retained 61 valid graphs and zero correct. Scope checks and deterministic destination assignment were still active.

The dominant loss already appears in **source-to-numerical generation**. A correct conventional solution removed the need to infer the entire algorithm from language and still yielded no functional solution. A smaller source-conditioned representation experiment with verifiable intermediate targets is a more discriminating follow-up than a larger search budget.
