# Symbolic executable graph v1

The [compiler](../../reflex/graph.py) accepts a list or tuple of up to 512 six-word signed i32 actions. All unused fields are zero. The first word is the operation code. Functions, blocks and values have symbolic handles 0 through 31. Function handles are program-wide, block handles local to a function and value handles local to a block. Handles remain stable when earlier rows are inserted. Row positions are ephemeral edit cursors.

| Code | Following words | Meaning |
| --- | --- | --- |
| 22 | function, argument kind | Begin a function. The first is 0 with kind 1. |
| 23 | block | Begin a block. Each function starts with block 0. |
| 24 | value, kind | Define an ordered parameter at the beginning of a block. Entry has the function's one argument. Other blocks take 0–15 parameters. |
| 25 | edge, value | Append an argument to the specified outgoing edge immediately before its terminator. |
| 14 | target | Jump with the edge 0 argument vector. |
| 15 | condition, zero target, nonzero target | Transfer edge 0 for zero or edge 1 otherwise. |
| 13 | value | Return a scalar. Root success commits the runtime's staged input and state. |
| 12 | result, function, argument | Call a function with a matching typed argument. Recursive calls use the bounded R16 stack. |
| 1–11, 16–21 | as in [R16](../native_modality_v16/abi/README.md) | Substitute typed handles for registers. IMM literals and ALLOC kinds are unchanged. SET_STATE, FREE and STORE have no destination. |

Kinds 0, 1 and 2 mean signed i32, i32 array reference and byte array reference. A value has one definition, either a parameter or an operation result. Uses refer only to prior definitions in that block. Every block terminates explicitly. Edge vectors match the destination parameter kinds exactly in order, even on back edges. All functions and blocks undergo validation, including unreachable ones. Effect order is row order. No graph operation grants raw address or device access.

## Drafts and execution

* Append the six numerical words of each action to a private draft. To revise one, call `edit(draft, command)` for a fresh copy. Commands `[26, index, 0, ...row]`, `[27, index, 0, ...row]` and `[28, index, 0]` insert, replace and delete. Use `[29, index, field, handle]` to select and bind an operand. The index is zero-based, and field 1 is the first word after the opcode. Intermediate edits can remain invalid.
* `inspect_graph(draft)` reports declared blocks, typed values, compatible value pointers by row and field, unresolved targets, reachability from the root, open positions, diagnostic errors and complete rows on success. A malformed prefix can stop analysis early. Candidate pointers for CALL and ARG cover all value kinds before signature checking. The diagnostics are for inspection. No textual representation is parsed into actions.
* `lower(draft)` finalizes the graph or raises ValueError. Each parameter arrives in the corresponding register by ordinal. Locally, a last-use scan assigns each definition the first free register after reading its operands. More than 16 live registers or 96 lowered rows cause rejection. There is no spilling or removal of unused operations. Simultaneous edge assignments drain acyclic moves before resolving cycles through register 15. Identity array transfers also validate liveness through MOV. A conditional jumps over the nonzero edge transfers to the zero edge transfers. Absolute jump and call addresses are patched only after layout.
* Run the returned four-word rows through [the existing C VM](../native_modality_v16/abi/vm.c) with private copies of input and state for speculative evaluation. R16 validates every packet, checks signed arithmetic and reference liveness, limits memory and counts fuel including inserted moves and jumps. Division truncates toward zero. Remainder equals the dividend minus the truncated quotient times divisor, with a wide intermediate. No caller-owned state or data changes on failure. The interpreter is compiled native code. These graphs do not add a direct machine-code generator. Legacy executable-page policies are unchanged.

## Independent checks

On Boat, run `python3 -m unittest -v experiments.native_modality_v18.test_graph` from the repository root with a C compiler and Python 3.11+. The suite compiles the original VM, then checks Python reference outcomes, transactional input and state, ordered edge transfer under fan-out and cycles, loop-carried swaps, nested loops with input mutation, recursive factorial, signed endpoints, stale references, byte bounds, fuel, stack and allocation limits. It also checks rejected graphs and draft isolation. These finite checks do not prove equivalence for every possible graph.
