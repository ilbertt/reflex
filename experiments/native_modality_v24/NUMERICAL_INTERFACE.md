# Elementary numerical choices

Each choice receives a dynamic menu of at most 26 descriptions. A through Z are distinct single-token vocabulary entries on the selected tokenizer. The model's existing output projection supplies scores. Only the gathered scores matter. The controller checks the winning numerical index and binds it to a typed action. Letters never form a generated string or program. This mechanism uses pretrained vocabulary rows without learning new action embeddings. It differs from both v23 training and conventional tool calling.

The model selects actions, claims a name from request spans, chooses types and references, decides whether to operate on one row or loop, chooses the initial carry and constructs expressions recursively. Each node is a separate choice. Parameter ordering and tree dependencies determine the emitted postfix order. The router allocates IDs, ensures capacity and lowers traversal order. Number extraction preserves signed integers and duplicate occurrences with their offsets. A selected occurrence is transported exactly. Values beyond i32 and fractional amounts require clarification. Runtime configuration supplies basic constants 0, 1 and 100. A field load carries the real stable ID rather than an ordinal. The oracle maps it back to a column solely for independent testing.

| Operation | Operand or semantics |
|---|---|
| 1 | Read numerical or date field by handle |
| 2 | Load selected i32 literal |
| 3, 4, 5, 6 | Carry, length, zero-based iteration index, current YYYYMM |
| 7–11 | Add, subtract, multiply, truncating division, signed remainder |
| 12–14 | Less, equal, greater |
| 15–17 | Boolean and, or, not, using zero as false |
| 18 | Select from condition, true value, false value, both values eagerly evaluated |
| 19, 20, 21 | Absolute value, negate, duplicate top |
| 22 | End function with one scalar result |

The guest derives checked R16 rows from the tape on execution and verifies it after restoration. Ten stack values, 40 actions, 96 lowered rows and 128 units of fuel per callback bound the work. Structural control becomes checked branches. Returning a value supplies the next fold carry. For zero records the fold returns the seed. Latest-row mode reads zero-valued fields on an empty table. Automatic updates execute the installed graph, never a new model call. The table widget supplies input fields, the labels and the Run control. A threshold binding compares the chosen result with an explicit constant. No application-specific opcode or request parser selects a schema, reduction, threshold or subscription.

For a concrete numerical fixture, [1,101], [2,17], [8,0], [22,0] computes field 101 minus 17. Reversing the first two instructions reverses the subtraction. Fixtures test the runtime and never enter neural evaluation.
