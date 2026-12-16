# Reflex after v23

## Can the numerical interface preserve operand identity?

[The v23 experiments](experiments/native_modality_v23/REPORT.md) found a reproducible translation advantage for the stack over direct graph generation. The selected model solved 16 of 115 known programs but copied no held-out numerical tape. Fresh numerical programming from human intent scored zero. The [resident scalar student](experiments/native_modality_v23/guest/README.md) restored five correct applications after reboot.

1. Cross familiar and withheld literal values with known and unseen structure. Start with one operand and two-operand permutations. Include noncommutative operations, renamed inputs and intermediate traps. Preserve the same goals and behavior judge at every stage.
2. Compare exact ID aliases to one-to-one untied input and output rows with the same positions and competing logits. Next introduce compression alone. Separate exposure to a new symbol from learning a new computational composition. Require reliable copy and binding before adding loops.
3. Keep the numerical stack and checked graph back end available as separate learning and execution interfaces. Preserve the historical guest and cold restoration checks. Delay hardware work until explicitly authorized.

[Historical releases](docs/milestones.md) retain the original experiments and reproduction procedures.
