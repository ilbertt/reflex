# G19 paired execution benchmark

On Boat, use Python 3.11+ with a C compiler and assertions enabled. Start at the repository root.

```sh
python3 -m experiments.native_modality_v19.bench /home/user/pairs.json
python3 -m unittest -v experiments.native_modality_v19.test_bench
```

The first command audits every witness before writing an offline corpus. Keep the generated JSON outside ordinary Git. The printed SHA-256 freezes the exact byte stream. The file is a list of v18-compatible records. IDs are split.family and test cohorts are A through E. Each case lists the original collection, initial state, status, result, new state and final collection. Give the model only the request and its permitted feedback. Never route a textual solution, test graph, lowered witness, family label or hidden outcome to the model.

## Curriculum

The first sixteen anchors reuse historical v18 witnesses, including three verified Coder teachers. Four scalar function examples expose unary subroutines in isolation. Subsequent programs combine independently specified numerical transforms with reductions, mutation and persistent effects. A fold accepts an explicit producer for each score. A separately specified bounded Python body gives its intended behavior. Every score is computed before filtering. The curriculum interleaves policies and skips generated duplicates using a coarse dependency key. The eight development controls square a scalar combination or predicate and either retain or replace state.

The structure count measures computational dependencies, including the shape of the reduction and side effects. These programs share a small number of control-flow templates. The audit reports a separate count of control-flow shapes. Neither count estimates the number of independent human concepts or the statistical power of the test set.

## Frozen panel

| Cohort | Goals | Interpretation |
|---|---:|---|
| A | 8 | Familiar anchors with independently phrased requests and new input/state pairs |
| B | 8 | Separate anchors with new wording and new pairs. Their witnesses permute real handles, reorder non-entry blocks and swap independent constants where present |
| C | 16 | Four each for triangular pair predicates, early-exit reductions, state-changing branch joins and calls inside loops |
| D | 8 | Ordered pairs of independently trained unary functions, composed in one program |
| E | 8 | Transform records in place, keep a checked aggregate in state and return the old state |

C holds out complete patterns from the training bank. V18 already examined nested loops and calls. Its triangular equal-pair control is related to the new nested-pair predicates. D shares a two-call shape with historical work and E programs share a scan shape with training. The unknowns are the complete dependencies and behaviors. A and B deliberately test reuse. Never advertise these two cohorts as discovery. In B, a changed witness does not by itself test neural invariance. Compare models on genuinely permuted live environments separately.

Each goal has three visible cases and forty hidden cases. The hidden bank mixes fixed adversarial cases and independently seeded random collections and states. Familiar controls exclude the same training witness's cases. The live guest panel is separate. Its six targets are excluded from training and retained objects.

## Audit limits and execution

A canonical key traverses rooted block and call edges by first encounter. Within each block, operand recursion identifies producers by use, preserving scalar types, parameter positions, ordered dependencies and observable side effects. The key erases handle names, literal data and independent definition ordering. The coarse key also erases arithmetic, comparison and division opcode distinctions. Keys can merge observably different programs, for example when overflow depends on evaluation order. Only execution decides functional success.

The script rejects a canonical C, D or E overlap with train, development or v18 witnesses. It checks all 43 cases for behavioral overlap against numerical v16 study, v17 corpus and v18 reference programs plus the current retained training and development objects. V16 and v17 use R16 directly, so the structural audit against those versions is limited to executable behavior. This audit cannot inspect unknown pretraining examples, arbitrary historical generated samples or every program in the entire repository.

The unrestricted host Python interpreter never executes generated source. The offline judge is the [v18 bounded AST interpreter](../native_modality_v18/bench.py). Unsupported expressions fail. Compiled R16 and its separately instrumented trace build must match the textual witness on every stored case. R16 fuel is 50,000 rows, lengths are at most 64 and checked signed overflow must preserve the original collection and state. A status of 6 requires that exact behavior. A passing audit establishes agreement only on the measured cases. The tests cannot prove mathematical equivalence for all inputs.
