# Native storage device

A controller receives a human request and integer observations. Its only device entry point is `Storage.step(packet)`. Packets are ordered lists or tuples of one to three signed 32-bit integers. Observations start with a status word. The device never parses assembly, source or JSON. The bounded interpreter runs on the host. Timings measure emulated execution.

## Control packets

| Request | Successful reply after status 0 |
| --- | --- |
| 1 | Node count and repeated (handle, type, parent, name-string handle). Root directory is handle 1. |
| 2 | Object count and repeated (handle, latest version, input type, output type, instruction count, word count, length-prefixed instructions). |
| 3, input type, output type | Begin an empty private draft. |
| 4, opcode, optional operand | Append an instruction and return the new instruction count. |
| 5, argument handle or integer | Verify and run the draft on a temporary copy. Return output type, value and changed-file observations. |
| 6, object, expected version | Verify and save. Return object and new version. Creating a new object requires expected version zero. |
| 7, object, version | Run that version on every existing file. On success install it as the arrival handler. Return object and active version. |
| 8, object, argument | Invoke the latest saved version. Return the same output layout as probe. |
| 9 | String count and repeated (handle, UTF-8 byte length, bytes). |
| 10 | Discard the private draft. |
| 11, file | Metadata values in field order below. |
| 12, file | Content byte count and bytes. |
| 13, object, version | Dependency count and repeated (object, pinned version). |
| 14 | Active object, active version and count of successful handler-driven arrivals. Before registration both active fields are zero. |
| 15 | String table of the last successful probe including temporary results. Uses the layout of command 9. |

Statuses 1–7 respectively indicate syntax, type, unknown handle, stale revision, permission, resource limit and conflict. Status 8 means that durable storage was unavailable. Failed transactions return only the status. A failed save or probe retains its draft for correction. Beginning a draft replaces it. Appending a malformed instruction leaves it untouched. Successful save clears it. Probe and run return a value word (zero for void) or byte count and bytes for a byte result, followed by changed-file count and repeated (file, parent, name). Preview-only string handles resolve in command 15. Preview-created node handles describe the sandbox copy.

## Executable instructions

Types 0–6 are void, file, directory, string, integer, boolean and bytes. The stack starts empty. A returned value must be the sole stack entry. A void return requires an empty stack. A call receives exactly one typed argument. A direct host packet for a byte-input block references a file's contents. A nested call passes the byte value directly.

| Opcode | Stack effect |
| --- | --- |
| 1 ARG | Push the typed argument. |
| 2 META, field | File → metadata. Fields 1–9 select name, project, date, type, group, version, parent directory, original name and file ID. Version and ID are integers. Names and descriptive fields use string handles. |
| 3 ROOT | Push the root directory. |
| 4 CHILD_DIR | Directory, string → named child directory, created if absent. |
| 5 MOVE | File, directory → void. |
| 6 RENAME | File, string → void. |
| 7 CALL, object | Consume one matching input and return the callee's typed result. |
| 8 CONST_STR, handle | Push the exact interned string reference. |
| 9 CONCAT | Two strings → concatenated string. |
| 10 EQ | Two same-type values → equality boolean. |
| 11 IF_FALSE_SKIP, count | Pop boolean and skip the given number of instructions when false. |
| 12 DUP, 13 DROP | Duplicate or discard the top value. |
| 14 CONTENT | File → immutable bytes. |
| 15 CONST_INT, value | Push a signed 32-bit integer. |
| 16 LT | Two integers → whether the first is smaller. |
| 17 ANY, predicate | File → boolean. Invoke a file-to-boolean predicate with this argument and each distinct candidate until it succeeds. Predicate evaluation has read-only access. |
| 18 PEER | Push the candidate file while inside a predicate. |
| 19 AND, 20 NOT | Boolean conjunction and negation. |
| 21 EACH_FILE, object | Invoke a file-to-void block once for every file present at the start of the scan. |
| 22 CREATE | Parent directory, name string, bytes → new file. Collisions refuse the transaction. |

The verifier checks branch target bounds and typed stacks at joins, the full return contract, referenced-object signatures and string handles. A saved block pins its dependency versions. If an unchanged draft was successfully probed, save also checks that no referenced helper has changed since that probe. Replacing a block requires the latest expected version and the same signature. The active policy stays on its pinned revision until explicit activation. An earlier revision can be reactivated. File identity survives renames and moves. The device preserves file contents throughout these operations.

## Isolation and persistence

A trusted caller constructs the synthetic namespace and supplies a session. A session pins one device, a permission mask and a private draft. The caller can attenuate permissions to read, modify data or publish code. Guest packets carry only local numeric handles. They cannot choose a host path or another device. File creation and arrivals cannot overwrite an existing name. Root traversal, embedded separators and relative path components are refused. There is no guest delete operation.

Each application, probe and synthetic arrival runs on a private copy. Data, executable references and handler installation commit together on success. A handler failure during arrival restores the previous namespace. Initial objects, new arrivals, temporary scanner sets, call depth, instruction count, available fuel, string size, bytes, nodes, executable versions and namespace size are bounded in `storage.py`. An event consumes a single shared fuel budget including nested calls and scans.

The host can persist a checksum-protected binary image using `dump()` and `load()`. These are trusted administrative operations. Numerical programs stay numerical inside snapshots. For durable concurrent use, `mount(kernel)` creates a capability using the existing v3 volume facility. `Storage.reopen(kernel, ticket)` checks that capability and reloads the committed image from the existing Reflex SQLite kernel store. Commits from separately reopened sessions use revision-checked SQLite transactions. A stale writer must reopen. Session drafts do not survive restart. The guest cannot supply an image, database location or volume capability through the numeric command channel.
