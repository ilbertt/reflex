# Numerical search guidance

The proposal executor keeps the v12 checked scalar SSA grammar, direct numerical heads, typed variation operators and counterexample-guided elite beam. Mode A runs the v12 model-free enumerator. B starts with neural roots and runs the existing ordered v12 search. C constructs batches of up to four previously unseen, well-typed actions from the same constructors. A 122–24–1 ReLU ranker selects the graph to execute against the actual numerical feedback. Only this graph can enter the elite population and become the parent of subsequent actions. D uses the same choices and switches to fixed-order choices when recent actions have repeatedly failed to match the replies. Roots and the pretrained revision head are shared by B, C and D. The fixed-order C control isolates the ranker within the same batched construction procedure.

The ranker receives hashed request words, counts of numerical opcodes, terminal opcode, callee identity, literal magnitude, graph size and edge span, mutation method, numerical parent/donor provenance, changed node indices and up to three prior concrete answers and probe coordinates. The learned score selects a complete transformation with its dependencies. The constructors decide which alternatives exist. The verifier, stopping rule and question generator remain deterministic. D's allocation is a heuristic driven by actual acceptance or rejection. The work receipts measure how often either policy actually runs.

After the primary protocol freeze, an additional control kept the same four-option queue and ceilings and combined fresh model-free grammar drafts with learned-ranked edits. In D with control 5, one to three quarters of attempted slots go to unconstrained grammar drafts, according to the two sources' smoothed label-match rates. At decision time the same proportion of turns selects the first valid grammar draft. The other turns rank the numerical edits. If a batch has candidates from just one source it uses that source. This control is supplemental. Control 4 on A runs six deterministic seeds across the same 768 attempts and uses reservoir sampling to retain full-budget diversity when the admission buffer fills.

## Training and verification

Restore the v10, v11 and v12 historical evidence directories under the corresponding experiment directories. From the repository root run

```bash
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m experiments.native_modality_v13.guidance.train --historical experiments --out /tmp/reflex13-weights
```

The compact per-action utility is the recorded independent exact verdict for v10 and v11. V12 supplies per-candidate testing and its utility is the exact verdict plus half the observed pass fraction. Candidate deduplication retains distinct prompt, proposal provenance and feedback histories. The trainer fits squared error on this utility, then selects the fixed final epoch among three seeds by development pairwise accuracy. Repeated historical name variants share one structural fold. The signature collapses all leaves and constant values and recursively sorts commutative operands. Training uses the historical verdicts as observations of bounded test behavior, including the limits of older experiment verifiers.

Before fitting, the trainer removes every historical training or development example whose target or proposal has a hash in the blinded overlap blocklist. The release includes the postfilter inventory, partition and counts. The exported weights are C hexadecimal float constants and live in the supervisor's read-only data. The guest supplies no task identifiers or reference graphs to the policy.

The standalone diagnostic runs an actual historical case with verbose numerical queues. Its independent host readout replays identical option rows and observations under the normal, permuted prompt and permuted feedback settings. The report counts changes to action choice and verifies the guest's transported scores. A change of choice measures sensitivity. It does not establish a performance advantage. Run

```bash
python -m experiments.native_modality_v13.guidance.diagnostic --image /path/to/reflex-v13.elf --out /tmp/reflex13-guidance
python -m experiments.native_modality_v13.guidance.readout /tmp/reflex13-guidance/historical-queue.json.gz
```

Review mode 3 reserves the final available reply for a structural counterfactual when a witnessed alternative exists. Mode 4 seeks one only when the ordinary probe search has been unable to distinguish the survivors. The guest generates typed alternatives from a survivor and a donor graph, checks each previously supplied answer, verifies that every survivor returns the same result at a new input, and executes the alternative at that same input. A COUNTERFACT receipt gives the common result, different alternative result, mutation and graph rows. A contradiction triggers the remaining bounded expansion when one is available or abstention. Installation requires a final independent protected trial against each supplied answer and explicit confirmation.

## Timing

BUDGET_WORK counts every protected candidate invocation, including the second execution of a two-step probe and verified cache replay. ACTIVE_TICKS brackets guest work and pauses between requests to the human. VERIFY_TICKS measures the protected trial path, POLICY_TICKS the small action ranker and HEAD_TICKS the earlier compact and foundation head work. These are components of total active time. The primary timed run leaves verbose tracing disabled. A neural forward pass is indivisible, so the active-time guard can observe a deadline after the pass returns. The guest records overshoot, skips remaining search, checks the deadline immediately before committing and restores the previous executable mapping if sealing consumed the remainder of the budget.

SOURCE_ALLOCATION provides the mode, control, edit options, grammar options, selected edit actions, selected grammar actions, label-matching edits and label-matching grammar actions. ACTION_COUNTS reports total ranker evaluations, queue decisions, learned choices and ordered choices. SEARCH_ACTION supplies the selected rank, queue width and index, decision source, transformation and ancestry, modified regions and match status. With /trace 1 each ACTION_OPTION carries all of its numerical rows and its score scaled by 1024. Diagnostic trace output is excluded from primary timing.
