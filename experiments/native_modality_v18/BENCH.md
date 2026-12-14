# G18 paired programs and held-out verification

Run from the repository root on Boat with Python 3.11+ and a C11 compiler.

```sh
python3 -m experiments.native_modality_v18.bench /tmp/pairs.json
python3 -m unittest -v experiments.native_modality_v18.test_bench
```

The first command writes a canonical offline JSON array after checking both the stock R16 interpreter and an instrumented build against a separate bounded Python interpreter. The second runs the audit and targeted rejection, mutation and overflow checks. Leave Python assertions enabled. Keep the generated corpus outside ordinary Git.

The Boat audit for this freeze yielded SHA-256 `9229b7b56541fec822c96ff4e4abe78a884bd2ada07ab5d83716d04dcfef1faa` for the 536,262-byte array.

| Split | Requests | Families | Distinct ordered opcode sequences | Executions | Expected overflow | Maximum R16 steps |
|---|---:|---:|---:|---:|---:|---:|
| Train | 80 | 17 | 17 | 3,520 | 97 | 970 |
| Development | 4 | 4 | 4 | 176 | 2 | 970 |
| Held out | 16 | 16 | 16 | 704 | 16 | 31,276 |

## Provenance and split

The first three programs use verified stock Coder responses for positive summation, negative counts and sum of squares. See zero-based records 0, 2 and 4 of `coder/generations.json` in the [v16 evidence archive](https://github.com/ilbertt/reflex/releases/download/native-modality-v16-evidence/native-modality-v16-evidence.tar.gz), member SHA-256 `330574f4cf822d185538785dca7c00cf2689bd91439b10903ead2cdd8d87a399`. Fences were stripped and signatures standardized. The remaining textual references and all symbolic graphs were authored independently of generated candidates. Training contains eight single examples and nine families with eight literal variations each. Parameter variants do not count as separate algorithm families.

The split audit prohibits duplicate prompts and IDs, shared family labels, and identical full numerical opcode sequences across partitions, ignoring all operands and literals. The first audit caught a development task with the same operation sequence as the positive sum teacher. Before training, its indexing convention was changed to one-based positions and the audit rerun. No held-out task changed. This check still allows shared primitives and subgraphs. For example, the held-out composition calls both scalar functions seen separately during training. Family labels record the intended behavior. They do not prove semantic novelty across earlier Reflex experiments or a model's pretraining.

The held-out panel covers length squared plus state, extracting length bit two by division and remainder, signed state classification, saturating increment, zero count, negative total, last state match, first positive value, state-filtered adjacent increases, equal index pairs, in-place prefix sums, endpoint swap, median of three, persistent odd count, magnitude followed by doubling, and a dot product with a scratch reversal.

## Functional scoring

Each request has four public cases and forty withheld cases. The deterministic per-family generator includes fixed signed limits, empty and full-length lists where applicable, plus randomized values. Median inputs always contain three elements. Cases contain input, initial state, status, result, new state and final input. Overflow status 6 requires unchanged state and input. Only compare the numerical outputs, status and visible effects for functional success. An observationally equivalent graph may differ in structure, execution cost or use of calls and scratch. Such a result alone does not demonstrate that the requested implementation strategy was learned.

Training may consume the training pairs. The held-out request and public examples may be exposed according to the experiment arm. Keep held-out source, actions, rows and withheld cases outside generation and candidate selection. Expose hidden results only for evaluation. Human-readable sources and serialized records are for offline evaluation and training.

The text judge extends the restricted v16 AST visitor with indexed stores and bounded shifts and bitwise operations. It never evaluates source in the Python runtime. Status −1 indicates unsupported syntax or a diagnostic execution error. Whitelisting excludes many valid Python idioms. Python division and remainder follow floor semantics, and built-in sum checks the final total while R16 checks every addition. The paired programs agree on the measured cases. This finite differential test does not prove equivalence on all inputs.
