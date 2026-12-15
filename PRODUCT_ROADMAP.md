# Reflex after v21

## Separate request understanding from graph construction

[The direct numerical controller](experiments/native_modality_v21/REPORT.md) solved zero of 64 held-out requests. On generated development tasks, systematic rewording cut the selected model from 145 to 20 successes on 256 identical computations. The 1.5B text control solved twelve held-out tasks while its numerical counterpart solved zero.

1. Cross independently written language with familiar and unfamiliar program structure. Keep computation, expected behavior, number of checks and input distribution identical inside each wording pair.
2. Compare the same backbone on conventional and numerical generation with a frozen readout and a trainable interface. Use execution, aligned-prefix diagnostics and controlled prompt changes to isolate semantic recognition, control-flow planning and producer binding. Preserve first-proposal correctness as the decision endpoint.
3. Require genuine live neural correction and safe cold reuse. Both v21 guest successes came from unguided edits. Keep deterministic recovery controls and the failure panel.

Retain emulation and the verified rollback, arithmetic, protection and resource checks. [Historical releases](docs/milestones.md) remain reproducible from their original tags.
