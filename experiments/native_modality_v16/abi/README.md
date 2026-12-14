# R16 v1 · bounded control flow and data

## Audit before adaptation

This comparison concerns the numerical program a model can request, rather than the language in which the surrounding runtime was written. “Restricted” means that a specific path exposes the capability under limits. “Runtime only” means that a mechanism exists but a generated row cannot direct it. “Missing” means the application ABI lacks the operation. See the [earlier ring-3 substrate](../../native_modality_v8/MACHINE.md), [policy fields](../../native_modality_v9/abi/v9.h), [16-row scalar compiler](../../native_modality_v10/machine/workspace.c), [stored records](../../native_modality_v14/machine/table.h) and [report linker](../../native_modality_v15/compose.inc).

| Operation | Through v15 | R16 path and boundary |
|---|---|---|
| Conditionals | Restricted. LT, EQ, SELECT and one record gate. SELECT's predecessors execute eagerly. | JMP and JZ choose arbitrary validated rows. A skipped branch consumes no fuel and can skip a faulting calculation. |
| Loops | Runtime only. A fixed fold revisits the same per-row program. | Arbitrary back edges, nested loops and carried register values. All runs have finite fuel. |
| Calls and recursion | Restricted. One level of inline CALL with pinned leaf revisions. Recursion missing. | Absolute subroutine entry, one argument, scalar return, independent register frames. At most 16 live frames. A reusable function must be linked into the same validated image. |
| Dynamic memory and references | Missing. Scalar operands index earlier SSA rows in compiler-controlled storage. | Eight simultaneous zero-initialized scratch allocations, typed and generation-checked references, explicit free. No raw address formation. |
| Arrays, strings and byte buffers | Runtime only. The bounded table and text front end exist. Scalar rows cannot index an arbitrary previous record. | Read and write variable-length signed or byte arrays. Strings are octets with an explicit length. No Unicode interpretation or terminator convention. |
| Exact arithmetic | Restricted. Signed i32, checked add/subtract/multiply. Fixed hundredths belong to the record schema. | Also signed quotient and remainder. Scaling, rounding and unit choices remain explicit application decisions. |
| Typed records and compound data | Restricted. Fixed triples and schema-checked projections. | Flat arrays can represent bounded records and parallel fields. No dynamic struct types or arrays of references. |
| Mutable state | Restricted. Last value, accumulator, confirmed report versions and explicit snapshot transport. | Private input copy plus one explicit staged state word. Durability requires a separate outer transaction. |
| Concurrent execution, timers and I/O | Runtime only for an arithmetic row. Earlier [v5 handlers](../../native_modality_v5/README.md), [v6 process workers](../../native_modality_v6/README.md) and [v7 lifecycle](../../native_modality_v7/README.md) expose scheduling mechanisms in their own environments. | The embedding owns queues, wake-ups, disk and cancellation. The interpreter is reentrant and has no implicit I/O. |

The v11–v13 search, verification and memory changes improve candidate discovery and selection. They do not give an oracle using the scalar row ABI a back edge or an indexed store. An in-place data-dependent sort, a reverse copy through a dynamically sized byte buffer and a bounded recursive procedure therefore separate runtime expressiveness from proposal quality. A model incapable of emission can still fail tasks whose numerical witnesses execute correctly. The deployed model need not expose the interpreter's whole vocabulary.

## Encoding and execution contract

[vm.h](vm.h) and [vm.c](vm.c) define the numerical boundary. Select the version through the outer container. A program contains a signed little-endian i32 row count in 1…96 followed by space for 96 four-i32 rows. Active rows contain opcode and operands A, B, C. Unused operands must be zero. Inactive rows are ignored, and producers should zero them before storage. Old SSA packets must stay on the original route. V16 reuses the four-word packet family, signed arithmetic semantics, literal and arithmetic opcode numbers, and the CALL opcode number. Branch targets and destinations now use explicit register/row indices. The straight-line v10 lowering assumes every operand was previously produced and limits expansion to one call depth. R16 therefore interprets the extended schema, keeping numerical memory non-executable. Its C interpreter is trusted code. The v15 generated x86 path retains its separate CPL3 and W^X checks.

Validation checks every active row, including unreachable ones, for opcode, unused fields, register bounds, immediate kind and target validity. Type and initialized heap identity are checked dynamically. Execution starts at row zero with 16 tagged registers. R0 holds the input reference. Other registers begin at signed zero. A, B and C in the following table denote register numbers unless the operand is labeled literal, kind or target.

| Code | Active operands | Operation |
|---|---|---|
| 1 INPUT | A | Set A to the original input reference, including inside a callee. |
| 2 LEN | A B | Set A to the number of elements in B. |
| 3 GET_STATE | A | Read the staged scalar into A. |
| 4 SET_STATE | A | Set staged scalar to A. |
| 5 IMM | A literal | Set A to a signed i32 constant. |
| 6 ADD, 7 SUB, 8 MUL | A B C | Checked B op C into A. |
| 9 LT, 10 EQ | A B C | Signed comparison into A as i32 0 or 1. |
| 11 MOV | A B | Copy the scalar or live reference B into A. |
| 12 CALL | A target C | Push a fresh register frame with argument C in R0. Continue at the absolute row target. On return write A in the caller and resume at the next row. |
| 13 RET | A | Return a signed scalar. At the root, publish the input, staged state and return value together. |
| 14 JMP | target | Jump to absolute zero-based row. |
| 15 JZ | A target | Jump when scalar A equals zero. |
| 16 ALLOC | A B kind | Allocate B elements of kind 1 signed i32 or 2 unsigned byte. A receives the reference. |
| 17 FREE | A | Retire the scratch object and invalidate all aliases. Freeing the input is forbidden. |
| 18 LOAD | A B C | Read element C in reference B into A, zero extending bytes. |
| 19 STORE | A B C | Store scalar C into reference A at index B. Byte stores accept 0…255. |
| 20 DIV, 21 MOD | A B C | Divide signed B by C with truncation toward zero, or return the corresponding signed remainder. |

All sources are read before destination overwrite. Every arithmetic result must fit signed i32. Intermediates are signed i64, including division. INT_MIN divided by −1 overflows and the corresponding remainder is zero. Zero divisors fail. Scalar integers cannot be cast to references. A reference holds a slot and a unique nonzero invocation-local stamp. Copy and call preserve the stamp. Free clears the slot's stamp. Reuse always gets a fresh stamp. References cannot enter array cells, persistent state or the return channel.

Lengths are 0…64 with indices 0…length−1. Input contains signed i32 elements. Scratch is shared across nested frames within a single call, automatically discarded on exit and zeroed on allocation. A byte element occupies one interpreter cell with checked byte semantics. The implementation uses bounded stack storage for eight scratch arrays, one private input, 16 frames and counters. No host heap allocator or ambient shared register state is used. There is no global address, persistent pointer or direct hardware-port capability.

The C caller supplies distinct non-overlapping buffers and an immutable validated program. Validation runs on every invocation. Charge one unit before each attempted valid instruction, including branches and returns. Fuel must be 1…1,000,000. A successful RET using the last unit succeeds. Exhaustion before a return gives error 5. Falling off the program with fuel remaining gives error 1. Allocations, calls and publication require bounded additional work per instruction. This is a deterministic instruction bound, not a wall-clock deadline. The caller must enforce appropriately sized job quotas.

Status codes are 0 success, 1 malformed request, 2 stale reference, 3 type mismatch, 4 bounds violation, 5 fuel exhaustion, 6 result overflow, 7 call depth limit, 8 allocation limit and 9 division by zero. A failed operation may update the used counter only. To run a candidate speculatively the embedding supplies private copies even for successful trials and publishes it only after verification. An interpreter success does not establish user intent, disk durability or correct application-level verification.

## Independent tests

Run on Boat from repository root with GCC or Clang, Python 3.11+ and the undefined-behavior sanitizer runtime.

```sh
python3 experiments/native_modality_v16/abi/verify.py --sanitize --out /tmp/abi.json
```

[verify.py](verify.py) independently packs signed little-endian packets, checks ctypes decoding and tests guarded caller buffers, exact arithmetic edges, allocation identity, nested stateful calls, recursive factorial, branching, random insertion sorts, search, byte reversal, filtering and failure after partial writes. Python built-ins provide the main references. A separate [host-only C oracle](native.c) uses libc qsort, a scalar search and a wide summation. No reference function is linked into the deployed image. The default 325 seeded rounds cover every input length five times. The checks are finite evidence, with no claim of unbounded completeness.

## Scheduler protocol

Use the production ELF with Python 3.11+ and QEMU on the designated remote host.

```sh
python3 -m experiments.native_modality_v16.abi.schedule "$ELF" "$OUT"
```

[The scheduler check](schedule.py) issues fresh human requests from [the independent task file](demos.json), supplies a scalar admission answer per task and verifies both results against the original table. It tests default allocation followed by three policy requests on the same pair of long queues. The score for language interpretation compares the selected policy to the requested policy. The scheduler check separately compares actual completions to the selected weights. Each sample has 1,200 dispatches. Four samples per condition permit exact round counts for equal and 3-to-1 weighted policies. Jain's index measures raw completion share. It does not account for different per-job instruction counts. Batch throughput includes the serial request and response. These phases run paused and explicitly advance work, so other traffic cannot change the denominator.

The responsiveness check times 20 read-only status exchanges while paused and 20 while both queues make progress. This is a serial round trip under emulation. It excludes drawing, inference and guest boot. Isolated cancellation and forced exhaustion then test work preservation, sibling progress, unchanged user records and recovery on the next invocation. The output directory receives schedule.json and the full bidirectional schedule.json.gz transcript. A failed assertion preserves the transcript for diagnosis.
