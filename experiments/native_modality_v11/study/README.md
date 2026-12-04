# Held interactions and confirmed memory

The frozen panel contains 36 new utterances for 18 paired intentions. Thirty-four specify a function. Two leave the desired computation unspecified. A confirmed function earns a success only if its independently implemented reference agrees on every signed scalar, boundary, fold and retained-state check. Each determinate case includes 96 seeded observations plus threshold and overflow probes and 12 longer sequences. The reference returns only the outcome of the question the system actually asks. An ambiguous user may decline to name an outcome. No user in this benchmark sees program rows.

| Frozen method | Successful requests / 36 | Correct installs | Incorrect installs | Abstentions | Questions | Both wordings / 18 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v10 calibrated hierarchy | 0 | 0 | 13 | 23 | 0 | 0 |
| First executable compact candidate | 0 | 0 | 36 | 0 | 0 | 0 |
| Compact four, clarification | 8 | 6 | 9 | 21 | 36 | 3 |
| Stock Qwen text four, clarification | 5 | 3 | 9 | 24 | 32 | 1 |
| Compact sixteen, fixed random questions | 9 | 7 | 6 | 23 | 50 | 3 |
| Compact sixteen, first random separating input | 9 | 7 | 4 | 25 | 38 | 3 |
| Compact sixteen, first boundary separation | 9 | 7 | 10 | 19 | 60 | 3 |
| Compact sixteen, maximum pair separation | 9 | 7 | 7 | 22 | 37 | 3 |
| Maximum separation with bounded revision and confirmation | 17 | 15 | 8 | 13 | 46 | 6 |
| Same revision with permissive choice at question limit | 18 | 16 | 9 | 11 | 46 | 6 |

The 23 unavailable or refused v10 hierarchy outputs include invalid proposals. Only explicit declines can score as correct ambiguous decisions in the greedy arms. The interaction arms treat an unchanged workspace after a request for clarification as an abstention. The stock textual control sampled one greedy and three seeded responses per prompt from the unadapted original Qwen, capped at 64 new tokens each. Across 144 proposals, it generated 1,666 tokens and 83 executable restricted expressions. Four is a proposal-count match. The models differ in numerical supervision, precision, inference architecture and output-token cost.

**Candidate availability.** The original compact candidate pool contained a function passing all held checks on 0, 6 and 7 of the 34 determinate requests at ranks 1, 5 and 16. The unconditioned compact-plus-foundation/edit pool covered 11 at K=32 and K=48. Of 27 initially uncovered requests, feedback triggered expansion on 20, generated at least one independently correct candidate on nine and led to eight correct installs. Scores on reference graphs absent from all audited training, development and prior held corpora were 6/18. The primary outcome on graphs absent from both training heads' support was 7/20. Program equivalence can transcend graph identity.

**Information and resource use.** The native deployed policy received 44 numerical answers and two refusals. Mean predictive entropy among answered candidate partitions was 3.06 bits. Twenty-two numerical answers contradicted every current survivor. On the other 22, log2(prior survivors / remaining survivors) averaged 2.93 bits. No issued observation tuple appeared in the hidden verification grid. Restricting the unconditioned compact population to 16, maximum separation found the same seven useful programs as the three comparison question policies. Its higher average partition entropy did not establish higher correctness.

The independent post-hoc search supplied each incorrect candidate and the frozen numerical reference to the same searcher solely to measure distinguishability. With the 32-probe budget, boundary and maximum-separation search distinguished 537/537 incorrect initial candidates from their references. The random-input search distinguished 536. During actual installation, the system knew only its own candidate set. Eight false confirmations survived all the examples seen before installation.

The 576 initial candidate streams across all prompts formed 501 function signatures on the shared 12-input screen. Of 4,320 within-request pairs, 127 agreed on that screen. For the first such pair where present, Z3 established universal checked scalar equivalence on 29 requests, found two genuine counterexamples and timed out once. Among first clearly differing control pairs it returned 30 witnesses and six timeouts. Every returned counterexample was independently executed. The solver runs offline and has a 250 ms budget per original query.

**Protected execution and retention.** Across both interleaved offline QEMU processes, all 932 ranked candidate streams, 36 final outcomes and 46 question/answer observations agreed with the host model. Each of the 2,718 follow-up CPU outputs matched its selected program; 2,090 also matched intended behavior at the applied machine state. The study also tests hidden ACC and LAST values offline. The median serial transaction took 30 ms for 16 compact-only cases and 10.63 s for 20 transactions that needed the foundation revision. Those timings include diagnostic serial output and immediate oracle replies, with concurrent emulators.

Every one of 23 confirmed repeats reused without another foundation inference. Eight retained the wrong intent. The ordinary first-ranked execution cache reused 36/36 wrong programs. The actual v10-hierarchy execution cache would reuse 13/13 wrong programs on this panel. In two separate, deliberately representable synthetic profiles, changing one previous answer invalidated the old version. Each profile recovered its revised computation and reused it, while another square object's revision and saved value 49 stayed intact. The conditional two-user experiment measures whether an existing distinction can be learned. It contributes no primary held success.

An opaque local QEMU migration checkpoint also preserved independent held subtraction across complete emulator process exit. The new offline emulator restored slot revisions, the saved example, a superseded square object and a separate slot's previous result. It reused the held object and returned 9, −6 and −6 with no new inference. A contradictory correction revoked that version. Rollback restored the previously confirmed square and returned 121 for 11. The separate slot retained 49 and later returned 64 for −8. This recovers guest RAM, device and CPU state through emulator storage. A cold boot still starts with empty slots.

## Reproduction

Run from the repository root with the archived study directory and v10 evidence restored. The top-level v11 reproduction command supplies paths for the pinned model, native feature library, compact weights and built ELF. These standalone modules expose their own CLI using `--help`.

| Module under `experiments.native_modality_v11.study` | Input and verification |
| --- | --- |
| `features` | Original quantized Qwen and v7 compact source. Replay compares all feature arrays exactly. |
| `text` | Pinned offline stock Qwen, four generations per held utterance. Replay compares token counts, expressions, seeds, rows and candidate order. |
| `experiment` | v10 frozen readouts, held features and textual outputs. Replay compares every deterministic outcome, instruction row, ranked parent, edit and numerical trace. |
| `diagnostics` | Raw comparisons and Z3 CLI. Replay verifies stored witnesses independently and reconfirms stored proofs; timeouts remain inconclusive. |
| `guest` | Offline published ELF. Each request begins with an empty workspace. The two linked tasks first synthesize a real square in slot zero. Replays compare actual answers, revisions, checks and selected programs. |
| `preference` | Two separate real guest boots, two conflicting covered behaviors, explicit correction and an unrelated slot. |
| `guest_report` | Cross-check every guest candidate, intent verdict and question with the host, then aggregate distinct graph splits from the support audit. |
| `checkpoint` | A fresh local file for the opaque QEMU checkpoint. The original guest exits before the recovery guest starts. Replay compares the recovered semantic state and subsequent behavior independently of checkpoint bytes. |

The archive includes compressed full per-request serial transcripts, samples, typed programs, answers and independently scored counterexamples. The real QEMU RAM checkpoint stays private and can be regenerated from the experiment image. Training or deployment never imports the verifier.
