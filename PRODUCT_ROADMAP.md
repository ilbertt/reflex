# Reflex v23 research priorities

## Can a model transcribe a known correct program into numerical actions?

[The v22 evidence](experiments/native_modality_v22/TRANSFER_ANALYSIS.md) shows a gap before deployment. The same 1.5B backbone solved 18/64 natural requests conventionally, yet none through direct generation or translation of a correct solution. Supplying the plan alone yielded zero. Supplying the operations and non-producer fields enabled 19 verified solutions.

1. Select a small set of verified source programs stratified by length, control flow and dependency complexity. Use disjoint programs for validation. Measure training reconstruction before evaluating transfer.
2. On identical inputs and judges, cross supplied operation identities with supplied producer bindings under fixed topology. Compare full and partial execution traces and the earliest divergent prefix.
3. Keep the unassisted first proposal separate from interventions. Preserve the cold-boot, arithmetic, storage and isolation checks. Scale the program distribution only when the model demonstrates acquisition on the small set.

Keep hardware deployment deferred. [Earlier milestones](docs/milestones.md) remain available for independent reproduction.

Use the [v23 preregistration](experiments/native_modality_v23/RESEARCH_PLAN.md) for the next decision. Test exact aliases and training reconstruction before interpreting held-out accuracy. Keep offline conversion, autonomous construction and guest installation as separate results.
