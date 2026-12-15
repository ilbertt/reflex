# Search

Opaque 8-tuples with arities `(3, 4, 5, 5, 3, 3, 4, 2)` (21600, lex). Field meanings stay in the evaluator. Search only calls `evaluate`.

R16 traps arithmetic overflow. The evaluator requires the exact status and unchanged input and state for these cases.

The main trial uses the entire Cartesian product. The optional pool stratifies a subset by sum of fields. The micro demonstration exhausts the 256 binary assignments. Only invalid vectors and exact duplicates can be discarded unconditionally. Public signatures do not establish equivalence.

The simplicity prior averages one minus each choice divided by its maximum. It favors low indices and can bias semantic choices. Fixed search sorts by the supplied score, then simplicity, then lexicographic order. With feedback, positive public pass counts select a center. Ties favor validity, simplicity and lexicographic order. Bucket by Hamming distance to that best observed vector, keeping the score order in each bucket. Rebuild only on a center change.

Dynamic search takes a ranked restart on attempts 1, 5, 9 and so on. It expands one-field neighbors of competitive candidates, preferring agreement with the best public candidate, then supplied score, simplicity and lexical tie break. This heuristic may skip correct solutions. A full pass does not shorten the diagnostic run. The first public survivor is fixed separately.

Proposed counts distinct vectors admitted. Expanded counts generated neighbor edges including duplicates, 21 per expanded root. Static ordering generates no neighbor edges. Each attempt materializes one complete vector. Exhausted means the frontier is empty. Wall times include sorting and evaluator calls. Input construction and model costs are added by the trial runner.
