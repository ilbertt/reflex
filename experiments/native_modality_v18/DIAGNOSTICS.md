# Aligned execution diagnostics

Run on Boat from repository root with Python, NumPy and a C11 compiler.

```sh
python3 -m experiments.native_modality_v18.diagnostics "$PAIRS" "$MODELS" "$V17_ORIGINAL" "$OUT_JSON"
```

Use the v18 corpus array, the root containing the three full v18 prediction directories, and the extracted v17 evidence root containing `models/` and `data/`. Predictions are archived GPU outputs. Scoring uses the unmodified C R16 VM. No model or adapter is loaded. Each checked program starts from fresh inputs. Numerical graph drafts pass through the same lowering and validation as independent candidate execution.

## Interpretation

These are **privileged diagnostic tapes**. The scorer concatenates one-step predictions after the correct reference prefix at each position, fixes the length to the reference, and excludes the final stop row. It does not repair a running program or query a model after a divergence. The underlying examples differ between the v17 sequential decoder (20 requests) and the v18 graph decoders (16 requests). Compare aligned errors descriptively only across these suites. Free-generation correctness belongs to the main evaluation.

Each `counts` pair gives hits and opportunities. A zero denominator means no such opportunity. Counts pool all test requests for that arm.

- `opcode` and `action` compare predicted codes and complete rows. `computational_opcode` excludes structural rows. `comparison_opcode` covers LT and EQ selection, including comparisons used as data. `condition` measures the predicate reference on conditional jumps. `destinations` counts both explicit graph branch destinations or the encoded R16 jump target. Calls are separate.
- `given_*` uses bindings predicted with the reference operation or hierarchical operation group. The hierarchical `conditional_fill` can see the entire reference plan and its operands. `joint_*` requires correct operation and field in the ordinary one-step prediction. Memory covers reference and index operands. Dependencies cover other value uses, including arguments transferred to target parameters. Bindings combine those, conditions and value definitions. Literals include element kind. Topology combines graph declarations, edge identity, branch labels and call destinations. These groups overlap.
- `exact_topology` requires all structural operations, including calls and returns, at the same positions and their topology fields correct. It ignores scalar computation and condition bindings. `exact_sequence` excludes stop, measured separately. Both are reference-layout tests, so an equivalent alternative can miss.
- For each reference block, replace only that block with the aligned prediction. `block_exact` measures identity, `block_valid` measures admission of the whole modified program and `block_substitution` requires exact visible behavior on all 40 hidden inputs. `different_block_substitution` excludes identical blocks. Graph entry blocks include the function declaration. R16 boundaries follow jumps, calls and returns and include targets. These are contextual tests. Unreached instructions may be untested.

## Interventions

Each `execution` row records the number admitted, fully correct, total, and first failing status per request aggregated across the panel. `by_id` preserves individual outcomes. Passing requires the expected status, result, state and final input on all 40 hidden cases, including checked arithmetic failures. Static rejection counts as invalid.

- `reference` is the all-fields control and must pass. `prefix` uses aligned predictions alone. `plan` gives the reference operation sequence or the hierarchical plan with predicted hole fills and bindings. `op` forces every opcode and uses the role-conditioned predictions for the operands. `control_rows` restores structural rows including their fields while leaving aligned predictions at other positions.
- `fix_X` restores only field group X within the forced-op tape. `inject_X` inserts only that group's predicted fields into an otherwise correct reference. `inject_opcode` inserts only predicted operations while preserving all reference operands, which can create arity and type errors. `all_fields` covers every active field.
- `changed_X` counts requests with mistakes on X. `harmful_X` measures failed injections among changed requests. `rescued_X` counts successful fixes among those changed requests that failed under forced operations. These interventions probe sensitivity to a specific representation. Counts do not add up to a causal attribution because fields interact.
