# Offline experience generator

[generate.py](generate.py) yields candidate records. The pipeline must still apply exclusion manifests, deduplication, independent checks and split assignment. A candidate is never a runtime action, a successful neural generation or evidence of novelty.

The streaming interface takes an integer seed and returns an unbounded iterator. Each candidate has human wording, conventional source, six-word G18 actions, family, loop depth, full-list passes and provenance. One pass denotes one outer scan, which can stop early. The triangular family also visits every strictly earlier reading for each outer entry. Scalar and endpoint access use no traversal. Every function consumes the same read-only integer list and saved signed i32, and produces an integer and next state. Overflow traps at the operation, rolling back the entire call.

## Generation and supervision

Each group shuffles eleven families plus a second draw of fold, selective, coupled, two-pass and first-match programs. A one-in-five draw requests a simpler expression. Bounded parameterized expression trees use position, length, current input, state, small constants and running values. The grammar supplies checked scalar arithmetic, conditional results, safe endpoint access, reductions, conditional updates, sentinel exits, first-match selection, two interacting accumulators, sequential passes, triangular pair iteration and branching scalar calls. This distribution is deliberately biased. A generation can exceed a graph bound, in which case that entire candidate is skipped. The observed family mix can therefore differ from the proposal mix.

[generator_compiler.py](generator_compiler.py) parses a restricted conventional function into a numerical graph. It accepts a fixed signature, a tuple return, scalar assignments and updates, comparisons, simple if statements, break, and for loops over the immutable input length or the surrounding index. Only add, subtract, multiply, element access, length and absolute value expressions are used. The generator guards endpoint accesses. The compiler does not prove arbitrary source safe. The VM remains authoritative on bounds, fuel and signed overflow.

Scalar locals become explicit block parameters. Edges carry typed definition handles with simultaneous assignment. Input and state can be reread in later blocks because the input is read-only and any state write immediately precedes a return. The compiler shares pure subexpressions within a block, emits separate loop edges, lowers magnitude through a branching scalar function and optionally outlines repeated-factor multiplication into another helper. This variant can change call depth and cost. It must still meet the VM quota.

Human phrasing and conventional source are generated together. The independent bounded source interpreter and checked VM detect execution mismatches. Neither can detect a shared error in the intended natural-language meaning. Family labels describe construction provenance and do not guarantee distinct semantics. Rewordings, constants, algebraic identities, equivalent layouts and call outlining can all overstate diversity. The family list and generator have no access to evaluation tasks. Family exclusions were coordinated at the level of categories before implementation.

[generator_layout.py](generator_layout.py) supplies two optional equivalence checks. Renaming fixes entry labels and changes producer, function and block IDs. Commutation swaps already-evaluated operands of addition, multiplication and equality while retaining evaluation order. Neither transformation contributes new tasks to the stream.

## Boat checks

From the repository root, with system Python and a C11 compiler, run the following under tmux.

```sh
python3 -m unittest -v experiments.native_modality_v21.test_generate
```

The tests cover source rejection, signed extremes, cancellation after overflow, early exits, function calls, nested and sequential scans, a seed-repeat check, alternate layouts, source interpretation and two numerical lowerings. The resident C lowering is exercised through its host test bridge under the 50,000-step research quota. This check makes no claim about guest inference or admission under the 4,096-step guest quota.
