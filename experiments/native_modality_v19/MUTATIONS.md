# Graph action mutations v19

Label-free single edits of symbolic graphs. No task names, no reference programs, no fitting.

`edits(actions)` yields `(category, command)` pairs. Each command is one `reflex.graph.edit` argument. The iterator is deterministic, at most 384 items, and round-robins the ten categories so the first 48 are spread across types and, within each type, across rows. A yielded edit is one `lower` accepts, and its emitted rows differ from the original when the original lowers. `lower` rejects the rest with `ValueError`.

`invert(actions, cmd)` is the preimage command. `edit(edit(actions, cmd), invert(actions, cmd))` restores the original rows for insert (26), replace (27), delete (28) and bind (29). `actions` must be the graph from before `cmd`.

## Categories

Slots and kinds follow `reflex.graph`. Handles stay in the defining block. New edge targets are used only when parameter kinds match that edge.

| Category | Single edit |
| --- | --- |
| wrong_source | Bind a source slot to another in-scope value of a compatible kind. Call args, edge args and branch conditions are left to their own categories. |
| loop_carry | On a back edge (target block starts before the terminator), rebind an argument, preferring a block parameter. |
| comparison | Rebind a branch condition. Swap signed less-than and equality (9 and 10). |
| state_update | Delete opcode 4 (`SET_STATE`) or 19 (`STORE`). Insert opcode 4, or a store, before the first edge argument, using values already in scope. |
| branch | Swap the two targets when both destination signatures match both edges. Otherwise retarget one edge to a non-adjacent block with the same signature, excluding pure returns. |
| off_by_one | Immediate ±1 (opcode 5, field 2), or a jump/branch target moved by one existing label when the signature matches. |
| signed_overflow | Negate an immediate or set it to `-2**31`, `-1`, `0`, `1`, or `2**31-1`. Rotate checked addition, subtraction and multiplication (6–8). |
| ordering | Swap the two scalar sources of a binary op, or the index and value of a store. Also duplicate a parameter-only state/store effect at the start of the block body. |
| call_argument | Rebind a call argument or forward-edge argument to another value of the same kind. Retarget a call only to a function with the same argument kind. |
| early_termination | Replace a call with immediate 0, 1, or -1, or with a move when the argument is scalar. Replace an edgeless jump or branch with a scalar return. Retarget an edge at a pure return block. |

One command cannot reorder two arbitrary rows or swap both ends of an edge vector. Those show up only as one-sided binds, operand swaps, or an inserted effect.

## Checker

```text
python3 -m experiments.native_modality_v19.mutations PAIRS OUT_JSON
```

`PAIRS` is a JSON list, or an object with `pairs` or `data`. Each item has `id`, `split`, `actions`, `public`, and `hidden`. Only `split=train` is executed. A case is `[xs, s, rc, result, newstate, afterxs]`. Rows are lowered, then run with `engines` from `experiments.native_modality_v17.corpus.build` and fuel 50000. A mutation is preserved only when every public and hidden case matches `rc`, `result`, `newstate`, and `afterxs`. Dev and test pairs are counted as skipped and not run.

`OUT_JSON` holds aggregates (`train_pairs`, `edits`, `rejected`, `preserved`, `changed`, `exec_errors`, `no_cases`, `baseline_mismatch`, `by_category`) and at most eight witnesses. A witness is `id`, `category`, `cmd`, `case`, `expected` as `[rc, result]`, and `got` as `[rc, result, state_match, xs_match]`, or an error name. Stdout prints only the six top counts. Nothing is fitted.

These checks do not prove equivalence. A preserved edit can still diverge on inputs that are not in the pair. A changed edit is a witness, not a repair.
