# V22 evaluation contracts

Run the steward on Boat only. Use the combined private checkout containing specs.json, wording.json, seal.py and test_seal.py. Run under tmux, with Python assertions enabled and a new output directory.

```bash
python3 -m unittest -v experiments.native_modality_v22.test_seal
python3 -m experiments.native_modality_v22.seal "$SEALED"
sha256sum "$SEALED/manifest.json"
```

## Independent language

The panel author first produced specs.json with 64 functional requirements and eight independent application specifications. The separate language author received only these requirements plus the shared input, state and arithmetic conventions. That author supplied W2 natural and W3 conversational phrasings in wording.json without the canonical prompts, numerical graph, source or expected outcomes. The steward reviewed both against the specification. W2 and W3 share an author. They are correlated observations. A behavior specification fixes original order, rounding and side effects where these affect results.

W0 uses the earlier generator's phrasing conventions. W1 introduces a fixed prefix and context-preserving substitutions such as accumulator for running value. W0 and W1 are controlled variants. The 16 development items have independently checked programs and identical case budgets. Their four prompt forms come from the panel author. They carry no blind language claim. The guest uses W2 only. There are no live prerequisites.

## Crossed goals

All computations consume an immutable signed i32 list of length 0 through 64 and one saved signed scalar. They return one signed result and either retain the scalar or save the result. The common interface requires checked intermediate arithmetic. On overflow R16 must report status six, zero result and the unchanged state and list. Tests include overflow followed by possible cancellation, empty lists, equal values, mixed signs, endpoint selection and length 64. The steward rejects duplicate finite semantic fingerprints on a shared 102-input diagnostic bank. This is an empirical collision check, not an equivalence proof over arbitrary inputs.

| Group | Goals | Reference structure |
|---|---:|---|
| A | 16 | Four familiar control-flow shapes, four distinct computations apiece |
| B | 16 | Four composed shapes with two-pass, early exit or callable behavior |
| C | 16 | Four withheld control-flow shapes including dispatch to distinct traversals |
| D | 16 | New families for adjacency, lag, reflection and suffix behavior |

Within each cohort, eight disjoint pairs differ in one behavioral requirement, such as strict comparison direction or whether to update the scalar. The two IDs in each pair reciprocally identify one another through counterpart. The four phrasings of one ID always share cases and references. Independently written wordings may also change surface phrasing between two members of a pair. This does not guarantee single-token counterfactuals.

The numerical witnesses use a restricted source compiler, with a steward-only extension for comparisons as arithmetic operands. Dispatch combines two separately compiled functions at a manually authored branch. The conventional label interpreter operates directly on the conventional AST with checked integers, separate from the compiler and R16. The oracle interpreter and compiler do share the authored source. The same computational mistake in both the specification and the source could survive these checks. Every reference executes with original handles and a permuted layout in the ordinary and instrumented VM. These implementations share the same C executor. Their agreement checks tracing, while the AST comparison checks behavior independently.

## Isolation

* Do not copy the panel or language authoring files, checks, manifests, exclusions, witness code, hidden inputs, private labels or guest materials into a training worker.
* The steward uses private records to compute exclusions and verify controlled exposure. Publish cryptographic commitments before fitting. Hashes alone do not enforce access separation.
* Export only the needed ID and wording to direct inference. Six public examples are available separately for post-generation feedback. Every host and development task has 96 additional hidden cases. Guest tasks have three public checks, six challenges and 96 withheld cases. The 8,880 case count counts each input once, irrespective of paired prompts, layout repeats and instrumentation.
* Keep correct source, typed semantics, abstract plan and correct binding interventions strictly separate from the sealed direct condition. Access privileged diagnostic information only after direct outputs have been locked.
* A release makes this panel retrospective. New blind trials require new independent tasks.
