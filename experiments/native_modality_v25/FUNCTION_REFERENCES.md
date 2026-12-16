# Function references

A function has an ID in 10–99 while installed. Deletion frees the slot. Resolve handles against the current workspace revision, since a later creation may reuse an ID. Field handles start at 100. Records, input type, last invoked and modified IDs, most recent creation, result, graph and bindings come from the guest. Selection and pointer state are transient. A function's revision tracks its last edit. Mode 0 reads the latest row, with zero fields for an empty table. Mode 1 folds over the table starting at a signed seed. Either returns an i32.

| Staged request after sequence masking | Effect |
|---|---|
| 12 id mode seed | Open a fresh or replacement definition. Existing policy persists. |
| 13 id operation argument | Append one operation. End with 22,0. |
| 14 id property value | Change size, placement or visibility independently. |
| 15 id trigger seconds | Choose manual (0), append (1) or interval (2) with period 1–86,400. |
| 17 id | Remove the function if referential integrity permits. |
| 18 id comparison threshold | Change or clear the highlight. |
| 19 id index operation argument | Change a single zero-based tape node and reevaluate. |
| 20 id | Invoke a named function in a preview. |
| 21 | Restore the previous generation as the only staged operation. |
| 22 id | Inspect by focusing the existing function. |
| 23 id oldField newField | Rebind all uses of a column, including date projections. |

Staged requests use the workspace revision and transaction id. Direct command 7 invokes one ID without the model. Commands 10, 11 and 16 label the workspace, add fields and rename fields. Command 5 selects one or more objects. See [wire.py](wire.py) and [the guest](guest/live_core.h).

Expression codes 1–6 read a field, literal, carry, row count, index and machine YYYYMM. Codes 7–11 use checked arithmetic, 12–14 compare, 15–17 implement logical operators, 18 selects, 19–21 take absolute value, negate and duplicate. Code 22 returns. Code 23 reads another installed scalar and 24 reads the year-month part of a calendar field. A full date is YYYYMMDD. The machine month is synchronized at boot. Restart at a month boundary before relying on calendar expressions.

The slot identity, tape and checked R16 lowering are separate from trigger metadata. Event edits terminate the controller turn immediately. The runtime can stage multiple independently chosen edits, including several subscribers on one append. For each policy-only admission, compare the affected object's definition, lowering fingerprint and other bindings and check untouched objects. A callback error aborts the event as a unit. The graph verifier cannot infer the intended target from the request. Inspect all cards when more than one exists and use the Run control on the intended card. The historical single-function adapter defaults to the first card.

The implementation has fixed durable functions and per-function scalar state. A draft can be discarded after inspection. There is no separate arbitrary state address space, persistent chain of revisions or user-programmable scheduler.
