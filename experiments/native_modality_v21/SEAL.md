# V21 independent evaluation steward

Run the steward only on Boat in an offline verification checkout. The panel is authored separately from the training generator. Each task pairs an independently written conventional function with a numerical G18 witness. The reference functions use the bounded diagnostic interpreter, with arithmetic checked after each primitive. No model output executes as Python. Each task has two human-authored phrasings. The same task ID, numerical contract and test cases apply to both. Paraphrases are paired observations, never 64 additional independent units.

```sh
python3 -m unittest -v experiments.native_modality_v21.test_seal
python3 -m experiments.native_modality_v21.seal "$SEALED"
sha256sum "$SEALED/manifest.json"
```

The command rejects overwriting previously generated files. A manifest commits to the bytes of each output. Reproduce from the original source version for exact Python and execution semantics. Digests are commitments, not access controls. After publication this panel serves as retrospective evidence and must be retired for blind tuning.

## Firewall

* Keep seal.py, test_seal.py, private.json, guest.json, witnesses.json and exclusions.json outside the fitting and inference environments. The data steward may use the records to remove overlapping training examples before fitting. Neither these exclusions nor the rejected training sample stream enter inference or retrieval.
* The public.json projection has opaque ID, request, paraphrase, six visible cases and a bank of twelve optional public probes. Expose only the relevant phrasing per run. Keep probe answers behind an independent query interface until the input has been selected. The direct numerical arm cannot use feedback or semantic candidate selection.
* The guest receives a request and the three fixed v19 input-answer pairs, plus the six fixed additional public observations for the resident safety protocol. Send the final two requests only after independently attempting the setup stage for each. A failed prerequisite must remain in the denominator. No reference graph or hidden result enters the guest.
* Preserve the order and the contents of the original attempts. Lock decisions before scoring the held-out cases. Never feed a private score or trace back to the generator.

## Panel and judges

Each cohort contains 16 tasks. A covers scalars, endpoint handling, conditional logic, folds, selective sums, prefix stops, early matches and two accumulators. B composes familiar mechanisms, including separate return and save effects, scalar helper chains and indexed weights. C reserves four complete control-flow topologies, each with four goals. These include two independent exits, a conditional calling either of two loops, a scan followed by a search using a computed threshold, and triangular nested traversal with early return. A task being in C does not prove its selected solution uses novel control flow. Verify canonical disjointness with the actual training set and audit successful outputs separately. D reserves the algorithm families prefix breach, longest run, neighboring transitions and drawdown or rebound from state. Naming differences alone do not demonstrate algorithmic novelty.

Eight live requests and two setup stages use independent practical prompts. The second request tests two distinct stopping predicates. The last two request a change and a correction after a previous version. All three ordinary probes for a given version must be interpreted independently with their supplied initial states.

Cases are [input, initial state, result, final state]. A null result denotes checked overflow, status 6 with unchanged state and input. Zero status requires the exact signed result and state and an unchanged input. Each host task has 96 disjoint hidden input-state pairs. The directed and seeded cases exercise empty and singleton arrays, equal values, signed extremes, intermediate overflow followed by cancellation, competing early exits, repetition and 64 entries. Guest and setup stages each have 96 hidden cases as well. Raw input-state pairs can recur across tasks. The holdout unit is the task.

For each of 8,346 cases, the C11 R16 VM and a separately compiled instrumented variant must agree for both the numerical witness and an identifier-permuted layout. The two layouts must match the checked conventional interpreter, including faults. The instrumented variant shares the VM implementation and checks trace fidelity. The independent conventional implementation supplies the semantic check. Host execution is bounded at 50,000 VM steps and guest witnesses must also stay within 4,096. Stored witness files contain the exact lowered numerical rows and alternate graph. These empirical checks establish bounded representability on the panel. They do not prove full-domain equivalence or practical discoverability.
