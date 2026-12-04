# Native candidate generation

A new request runs the frozen v10 distilled controller and its trained numerical readout. The decoder scores a width-128 typed postfix beam, then lowers finished expressions to workspace SSA. It ranks up to 32 distinct objects for each head. The session initially receives up to 16 executable compact candidates. The lexical input exposes typed references and literal positions. The grammar enforces arity, backward references, types and the installed dependency. It contains no prompt-to-operation dispatch or application implementations.

When examples rule out the first pool, a second wave runs the guest Qwen encoder on the original words. The numerical backbone returns pooled hidden states to its v10 readout. If slot 0 holds a callable dependency and the destination is another slot, its trained caller readout shares those same hidden states. No example or reference program enters the encoder. Supplied scalar observations constrain the *search* through isolated guest executions, up to three observations per proposal. The session checks complete sequence observations on the returned objects. This design can miss a good program when an unfiltered sequence-only revision list fills up.

For a 32-candidate revision budget, the generator reserves its first 16 entries for structurally distinct passing foundation/caller outputs, interleaving their original beam ranks. It then tries up to 768 deterministic edits to the top 16 nonempty ranked positions of each source. A single-row substitution copies an actual emitted instruction with its numerical arguments. A fragment graft replaces a node with a donor dependency tree and remaps its backward references. Both edits require a valid type assignment. Remaining positions can take unused direct candidates. Empty declines are excluded from executable pools. The source and original rank accompany every candidate. A revision rank identifies the deterministic construction attempt. Each wave eliminates duplicate graphs independently. The session can additionally collapse duplicates across waves and compare observable behavior.

| Source ID | Origin |
| --- | --- |
| 1 | v10 distilled compact readout |
| 2 | v10 foundation readout |
| 3 | v10 caller readout |
| 4 | Substitution of one row from a model-emitted parent |
| 5 | Graft of a dependency tree from a model-emitted parent |

`v11_edit_origin` returns the two parent source IDs, numerical beam ranks and edited SSA node indices. `v11_parent` returns the full pre-filter parent rows from the latest generation. The guest profiler exposes compact and foundation inference calls, foundation token count, elapsed TSC ticks, individual validation trials and attempted edits. Every wave recomputes compact features. A second wave makes one additional Qwen pass. No runtime optimization caches hidden states across waves.

## Replay

From the repository root, set `V10` to the restored v10 evidence directory and `V11_GENERATOR_EVIDENCE` to a writable directory. The old model features and numerical readouts are under `$V10/learn`. The host C library requires Clang and the v10 Python environment. The guest links `gen/bridge.c`, `gen/candidates.c`, v10's original decoder, and all four v10 readout binaries with `V10_LINK_HEAD` defined.

```bash
python -m experiments.native_modality_v11.gen.diagnose --v10 "$V10" --out "$V11_GENERATOR_EVIDENCE"
python -m experiments.native_modality_v11.gen.audit --v10 "$V10" --out "$V11_GENERATOR_EVIDENCE"
```

Append `--check` to each command for comparison against the archived evidence. `host.py` invokes the same native implementation on stored encoder features. The held v10 audit independently rebuilds every model-derived edit and records full parent graphs, both edited node positions, candidate rows, all scalar inputs, corresponding outputs and validation execution counts. An output of JSON null means checked signed-32-bit overflow. The protected guest supplies actual code execution, state-isolation tests and hardware-emulated timing for the standalone trial.

## Frozen v10 observations

On the historical 30 executable requests, compact beam ranks 1, 5 and 16 contained an empirically correct answer on 4, 8 and 14. Adding up to 32 foundation/caller/edited candidates raised coverage to 16, including one case first reached by a generated edit. All 30 cases used boundary and randomized held-out checks. The two intentionally ambiguous requests were excluded from executable-pool coverage. For 15 requests an offline oracle located one scalar input that contradicted every initial hypothesis. Given only that input and its answer, revision recovered a program passing the entire behavioral grid for 5. This assisted diagnostic measures the generator after an informative answer. It does not measure autonomous question selection.

The audit checks 1,621 released candidate records from 75 waves, including 318 row substitutions and 328 grafts. All 646 derive exactly from the recorded model outputs. Greedy compact and foundation scored 1/32 each. On the ten compact predictions with matching reference length, replacing leaf operands alone made 8/10 pass the held tests, replacing opcodes alone made 5/10 pass, and replacing edges alone made 1/10 pass. These overlapping interventions use expert rows offline. Two of twelve literal-bearing prompts lacked an available signed value or its opposite in the extracted bank. The v10 calibrated router sent all 32 cases to the foundation head and missed one success achievable by choosing the other arm. All nine reused exact-cache objects were incorrect.

On v10's separate linked benchmark, all three generated callees passed their own checks. With each callee held fixed, the greedy trained caller achieved 12/12 supported phrasings and 3/12 independent phrasings. Among the 12 independent phrasings it accepted three wrong callers that did invoke slot 0, and rejected six requests. The first 16 compact candidates contained no passing linked caller. Adding the first 16 revision proposals raised coverage to 12/12 supported and 6/12 independent. The full 48-proposal budget gave the same result. All 18 successes had a passing candidate that used a native call. The numerical instructions and immutable callee were sufficient for every reference behavior. Half the independently worded goals still lacked a passing candidate in the full bounded pool.

## Historical disagreement search

Run `python -m experiments.native_modality_v11.gen.search_audit --out "$V11_GENERATOR_EVIDENCE"` after the diagnosis. Add `--check` to replay the deterministic semantic evidence. The timing file records the median of three local host calls per request, including the Python binding and data transfer. The semantic replay uses a second independent Python execution callback to collect all tested probes; it verifies the C search's selected partition against those outputs. Regression fixtures exercise a first-call overflow from an eagerly executed intermediate, two-step accumulator carry and a pair first separated by the second event updating LAST.

Across 30 pools of 16 real initial candidates, an independent set of 512 numerical probes exposed differences in 3,523 of 3,600 candidate pairs. It also exposed 465 incorrect proposals among the 480. The table shows outcomes at a 32-probe budget. Expected information uses the entropy of the selected output partition with a uniform prior over the distinct candidate graphs. A wrong candidate is eliminated only when its output disagrees with the target on the selected question.

| Question selection | Pairs separated by chosen question | Wider-distinct pairs missed by all 32 probes | Mean information (bits) | Wrong proposals eliminated by chosen question |
| --- | ---: | ---: | ---: | ---: |
| First separating random | 3,245 | 26 | 3.342 | 451/465 |
| First separating boundary | 2,955 | 18 | 2.418 | 388/465 |
| Maximum pair separation | 3,455 | 18 | 3.537 | 458/465 |

At budgets 1, 5, 16, 32 and 64, maximum separation selected a question distinguishing 2,955, 3,356, 3,409, 3,455 and 3,463 pairs respectively. Doubling 32 to 64 probes still missed the same 18 wider-distinct pairs. Each method evaluated 15,360 candidate executions at budget 32. For maximum separation, a pair with a discoverable difference first separated after 1.28 tests on average, although all 32 probes ran to compare partitions. Median host time for a complete search was approximately 30 µs per request. No formal equivalence follows from an unresolved pair. The trace includes an independently observed numerical witness for up to two missed pairs per request, method and budget.
