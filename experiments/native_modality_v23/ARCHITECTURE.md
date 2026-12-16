# V23 model protocol

## Two controls before transfer

1. The alias test maps each existing ID i to V+i and shares the corresponding input and output rows. Each path gets the same padding, logical positions and full V-way softmax. Check equality of hidden states, raw scores, probabilities and greedy choices at each step. Fixed-length continuation is an engineering check, separate from free EOS-terminated functional scores.
2. The indexed condition selects a programming cue per elementary action, cached at the input to the final two blocks. Project the normalized last hidden state against normalized pretrained output rows for those cues. Decoding now uses a smaller, different softmax. This condition cannot inherit the equivalence claim above. Multi-token cues use the last output row and the contextualized cue input.

## Fitted interface

The lower Qwen2.5-Coder layers encode requests or offline source. Numerical history enters the final two blocks directly. A dedicated input and output vector per symbol, rescaled input, shifted targets, logical positions and causal mask define the interface. Cross-entropy averages over real positions through STOP. No pointer lookup, grammar completion, numerical example, conventional decoder or semantic search participates in free R4 inference. The alternative A uses the historical masked graph controller and loss.

| Arm | Intervention |
|---|---|
| A | v22 source translation with relative references, typed pointer attention and rank-eight updates |
| B | Frozen coding transformer, train new semantic stack input and readout |
| C | D with incremental release of action types, and earlier ladder inputs on two of eight updates |
| D | Semantic stack input and readout plus rank-eight residuals on Q, V, O and MLP down projections in the final two blocks |
| E | D with two of eight updates using conventional generation replay |
| F | D with random action and output vectors |
| random | D with randomized backbone and cues from that backbone |
| G | Stock conventional generation in the bounded offline judge |

C releases a seeded subset of 44 action types across six consecutive equal training periods. BOS and STOP remain trainable throughout. Frozen anchors and released rows occupy exactly one slot per action in every period. This changes parameter sharing, without adding competing duplicates to the softmax. Inputs also change in C. The curve is longitudinal and confounds training time with migration. Compare final C with D, and compare the fixed indexed projection with the exact ID alias separately.

Use the same 480 updates and 24 draws per step for all central fits. A is task-specialized, assigning every update to translation. Other central fits interleave five translation, two intent and one numerical copy minibatch in each eight, with the noted modifications. Thus matches concern example draws, not equivalent source counts, FLOPs or update targets. Hold the model fixed across programs within an arm. Select on development before opening the final panels. Full numerical and conventional outputs are separate evidence.

## Intervention boundaries

Free T7 sees only the prompt. T3 sees source. T1 sees numerical history plus a copy cue. T5 and T8 consume the previous numerical program plus an edit instruction or full replacement requirement. These are zero-shot transformation probes. T4 receives a numerical listing and glossary in the offline conventional prompt. It does not enter deployment. The guest uses a different, fully trained resident student.

The teacher condition measures predictions on reference prefixes. Online oracle conditions fix operation and control positions, operand and control positions, control positions alone, or the first mismatched symbol. They do not veto wrong predictions at other positions. Single-error repair thus includes residual failures due to subsequent errors. Reference-suffix splices are diagnostic only. An incompatible boundary can break an otherwise equivalent serialization.
