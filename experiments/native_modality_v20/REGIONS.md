# Typed regions and the search boundary

[reflex/regions.py](../../reflex/regions.py) exposes a direct numerical graph editor and a bounded family of composable edits for the ranking comparison. Both produce the six-word [G18 graph](../native_modality_v18/GRAPH.md). Only checked R16 runs. Source programs, prompts and diagnostic traces never enter these APIs.

## Construction domain

Each coordinate selects a producer, a connection, an effect or a region. The machine allocates labels and local producers, threads live arguments, relocates edges and lowers the result. The eight choices have a Cartesian product of 21,600 expressions. This is an upper bound on distinct behaviors. For example, the product of a zero seed and an ordinary input is still zero, and multiplying by one is an identity. Conditional evaluation and intermediate traps make some apparent arithmetic identities unsafe.

| Field | Choices in numerical order | Interface |
|---|---|---|
| 0 | 0, original state, 1 | Seed scalar a |
| 1 | continue, break at zero, break at negative, break at original state | Early exit before consuming x |
| 2 | accept all, positive, negative, equal to state, nonzero | Accepted edge or skip edge |
| 3 | x, 1, index i, x squared, x minus original state | Scalar y on accepted edge only |
| 4 | add, subtract, multiply | a and y produce next a |
| 5 | absent, accumulate updated a, count accepted items | Optional carried b initialized at zero |
| 6 | identity, magnitude, call square, lower bound by original state | Transform exit value r |
| 7 | retain state, save returned scalar | Effect after successful computation |

The entry argument is one live i32-array reference. State, index and results are signed i32. The header checks i against input length before any element read. The early-exit region encloses the conditional update when both are present. The gate can skip an item by jumping back to the header with i advanced and a and b untouched. An accepted item updates a, then b if present. Both paths increment i exactly once. No region mutates the input. The exit merges exhaustion and any early break. Its parameters are a and optional b, giving r equal to a or checked a+b respectively.

Magnitude has two terminal blocks. The lower bound branches with different typed arguments to one shared destination. Post square always calls a separate scalar function. An in-loop square shares this callee when present and also uses a call for lower-bound postprocessing or identity without a gate. Other in-loop squares are inline to bound size and keep the gate-plus-call composition separate. This allocation rule is fixed across rankers. Call placement is mechanical. The model receives no credit for choosing inline versus outlined code independently. Conditional branches and shared callees are real executable edges.

The bounded grammar has one forward scan, optional nested **branches**, optional early exit, at most two carried arithmetic values, and at most one nonrecursive helper. It lacks arbitrary loop nesting, dynamic indexing, array writes and independent loop bounds. The direct editor permits more general graphs. A solution found with a wider editor cannot be used to establish reachability inside the ranking domain.

## Edits and publication

`build(v)` accepts eight signed integer words. `edit(v, [[field, value], ...])` sets choices against a private copy and returns the new vector only after validating the complete graph. Zero disables optional components. For instance, setting field 1 inserts an early-exit region and field 5 can extend the loop signature and reconnect both back edges and the exit. Changing both requires two decisions even though many graph rows change. The compiler rematerializes the bounded graph. A vector edit has no authority over unrelated objects or user data.

`transaction(graph, commands, verify=..., checkpoint=...)` operates directly on graph rows. Row positions refer to the current draft. All indices are zero-based. Payloads are flat sequences of six-word rows.

| Numeric record | Effect |
|---|---|
| 29, row, column, value | Rebind one active operand, including a live pointer, edge or call target |
| 30, row, delete count, payload… | Insert, remove, replace or compose subgraphs |
| 31, row, fresh label | Split before an instruction, inferring and passing all live-in pointers |
| 32, jump row | Combine an adjacent unconditional successor, mapping parameters back to source handles and renaming colliding definitions |
| 33, function, payload… | Replace that function's blocks while retaining its argument signature and other functions |

Multiple splices and rebindings may temporarily leave unresolved edges. Split and combine require a valid input draft. A split cannot occur inside the argument list of a terminator. Any remaining incoming edge to a removed label must be reconnected. The editor rejects detached blocks, missing producers, mismatched argument types, duplicate definitions and invalid scope. Up to 96 edits, 96 graph rows and 96 lowered instructions are allowed. G18 admits up to 15 parameters per block and 32 local handles. The resident subset also limits definitions to 15 per block and has its own validator.

The verifier receives private copies of the draft and its lowering. Only literal True accepts. With no verifier, a returned draft has passed structural checks only. These APIs never install a graph, commit a generation or modify a disk. A caller must separately validate required behavior and use the resident admission and checkpoint protocols. Exception injection through the checkpoint callback tests discarded drafts before publication. Power loss during storage requires separate boot tests.

R16 checks arithmetic at every operation. Signed overflow is fault 6, including negation of the minimum value. Unsigned arithmetic and wraparound are outside this search language. Input length is bounded by 64. The scan terminates after at most that many consumed items plus the final header test. The general editor permits loops and recursion, so VM fuel, array bounds, memory capabilities and call depth remain authoritative. Faults discard staged scalar and memory effects.

## Verification on Boat

```sh
REFLEX_R20_FULL=1 python3 -m unittest -v experiments.native_modality_v20.test_regions
```

The full sweep compares independent Python and compiled resident graph lowerings for every vector on three input/state pairs. It checks return status, output, state, array and a 4,096-step ceiling. This tests lowering agreement on those cases. It is neither an all-input proof nor a substitute for independent functional witnesses. Directed tests additionally exercise helper replacement, a nonterminating recursive callee, alias writes, rollback on bounds faults, overflow after a seemingly neutral edit, stale edges, alpha-renaming, interrupted construction, rejection and continued execution of the unchanged graph.
