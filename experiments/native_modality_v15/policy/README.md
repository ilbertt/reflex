# From a human request to native IDs

The v14 operand head ranked offered graphs. It could not select a graph missing from that queue. Here the neural policy scores a finite family of reusable two-stage row computations. Runtime validation still needs to check live object versions, examples, compatibility and user confirmation. Request scores alone cannot establish correctness.

The first four heads choose an inner operation, an accumulator operation, which of two columns comes first, and a row filter. Their joint proposal is five integers, with the second input constrained to the opposite column. Both operation IDs are numerical references. For each admitted row the inner operation consumes the two values and the accumulator operation consumes the prior accumulator and that result. The initial value is zero. Inner IDs 0, 1, 2 denote addition, subtraction and multiplication. Outer IDs 0 and 1 denote addition and subtraction. Gate 0 passes every row, 1 requires a nonzero third field and 2 requires zero.

The other two heads choose presentation (number, bar or history) and event (manual or automatic). `p15_both` emits all decisions in one sparse pass. `p15_rank` and `p15_view` also work separately. The deterministic control uses a fixed list of literal cues with additive votes, the same priors, the same ordering and the same candidate set. The neural path has no dependency on that list.

## Fit and verification

Run these commands from this directory. The test requires a C compiler and Python 3.9 or later.

```sh
python3 train.py
python3 test_policy.py
```

The first command refits and checks the exact committed header. Pass `--export` only to regenerate it. The second independently runs the fit, compiles the freestanding header in a host harness and checks every rank, score and view using Python integer arithmetic. It also checks ties, order reversals, flag polarity, unknown words, case, punctuation, truncation and the lexical control. If a Mac linker rejects the default SDK stubs, select a compatible installed SDK with `SDKROOT`.

Training reads only `atoms.py`. Each of 442 labels describes one axis. Empty words and shared ambiguous spans are filtered during vocabulary construction. Each independent projection uses ASCII token unigrams, bigrams and trigrams weighted 1, 3 and 5, eight learned ReLU units and a learned linear readout. The trainer fits squared error over 70 shuffled epochs with fixed per-axis seeds. It exports signed Q8 weights. The model stores 745 sparse rows plus 15 readout rows, or 6,080 fitted scalars. Each row has eight weights. The x86-64 object contains 24,128 bytes of tensor data including fingerprints, padding and alignment. The 64-bit FNV-1a fingerprints are collision checked within the fitted vocabulary. Unknown inputs can in principle collide.

Training resubstitution was 442/442. The C check matched Python on 510 requests and 18,360 ranked proposals. Python 3.9 and 3.14 produced identical header bytes. These are implementation checks. Only the independent end-to-end trials measure transfer.

## Limits

Inputs are limited to 1,024 ASCII bytes. Each head sees at most 1,024 spans at each length. At the export bound of 1,024 per coefficient, hidden sums fit signed 32 bits and readouts use 64-bit products. The four summed scores fit signed 32 bits after division by 256. Scores are additive preferences with a small prior for forward addition, all rows, numeric display and automatic refresh. Ties use fixed lexicographic enumeration. There is no calibrated confidence or implicit abstention. Unknown requests can rank a default first. Ambiguous phrases may activate multiple heads and local spans cannot model long-range scope. The model cannot infer alternative schemas or new operation classes outside the 36-plan grammar. Permutations of commutative operations can agree on output even when wiring differs.

