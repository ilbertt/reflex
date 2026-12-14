# Reflex after v19

## Next test · can an execution-guided search build new control flow?

The [v19 evidence](experiments/native_modality_v19/REPORT.md) narrows the problem. The combined model improved teacher-forced operand binding, yet all 56 valid candidates on unfamiliar control-flow requests reused a training shape. Free generation, learned repairs, deterministic edits and both text controls scored zero on those 16 requests. The training corpus had 180 dependency graphs but just five control-flow shapes.

1. **Measure reachability first.** Give the same typed block and region edits to bounded model-free and neural search. Demonstrate that the edit space can construct the targets from incomplete programs without oracle subgraphs. Include entirely withheld nesting, join and state-update families.
2. **Learn to choose whole regions.** Use observed transitions, counterexamples and multiple equivalent implementations. Train on real failures that require a missing branch, block or dependency. Compare with scratch and retrieval under the same time and execution limits. Report abstentions and wrong installations.
3. **Keep the product gate independent.** Require six fresh requests, successful graph modification after reboot and correct new inputs with inference off. Preserve all v18.1 and v19 checkpoint, isolation, arithmetic and compatibility tests.

Keep autonomous device control secondary until it handles an unseen protocol transition. Continue in emulation and leave physical hardware and Omarchy untouched. [Historical milestones](docs/milestones.md) remain reproducible from their original tags.
