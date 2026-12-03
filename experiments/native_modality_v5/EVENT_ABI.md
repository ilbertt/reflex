# Event device and typed executable objects

The v5 device runs numerical policies over synthetic file buffers, jobs, a logical clock and finite virtual resource allowances. It accepts a seven-integer event and a bounded stream of integer packets. No guest operation accepts a host path, PID, command, Python callable, source program or JSON request. The runtime shares v3's volume capabilities and SQLite compare-and-swap discipline. Typed DAG nodes, object versions and resource counters belong to v5. The host can reload the same image without a model.

## Event delivery and resources

An input contains `(kind, timestamp, file, job, load, free_memory, value)`. Event kinds 1–7 are file arrival, file modification, timer expiration, input, job completion, resource change and synthetic device input. A zero file or job denotes an absent reference. A load or memory field of −1 retains the prior external value. Timestamps are monotonic and same-time deliveries follow the producer's order. Object and job IDs are stable and positive. The host creates synthetic inputs through the fixture-producer interface. `arrive` supports atomic file insertion with handler execution. A rejected arrival leaves the original store intact.

The first handler sees a CPU budget of `100 - load` units and the supplied amount of free memory. Each successfully started job reserves its estimated cost and memory for the remainder of **this event**, completes at the current simulated time and invokes its pinned file-to-void work if present. Insufficient budget or an unmet ready time leaves the job pending. Scans take snapshots of ascending pending IDs or file IDs. A second scan observes the state after the first. The model decides which guards and order to apply, whether to alter priority, which jobs to defer and when to scan again. The host does not sort jobs by policy priority or automatically start them on the next tick. Deadlines are observations for the model and verifier.

A successful start queues a completion notification. When a completion handler is registered, the device invokes it after the outer handler in FIFO completion order. These callbacks share the same transaction, remaining capacity and fuel, including any additional completions they cause. Unregistered kinds still advance the synthetic input clock. The receipt is `(0, kind, handler_slot, handler_version, cpu_used, memory_used, instruction_fuel_used)`. A zero handler slot denotes an unhandled event. The separate snapshot counter for internal completion callbacks avoids double-counting external input events. This simulator has no asynchronous hardware clock or host process scheduler.

## Native control

The packet verbs and instruction numbers are enumerated in [event_abi.py](event_abi.py). A nonempty failure receipt contains only the status. Status values 0–7 mean success, malformed, type mismatch, unknown handle, stale revision, denied, quota and conflict.

| Packet | Effect |
|---|---|
| `DISCOVER` | Read all latest verified descriptors in handle order. Each row has an explicit length. |
| `BEGIN input output`, `ADD op operands...` | Start a private executable draft; append a node. Nodes receive consecutive register numbers starting at one. Register zero contains the typed block argument. |
| `PROBE argument` | Simulate the draft on a disposable copy. An event argument uses all seven field words. Numerical results carry their type. Buffer outcomes carry width, height, length and bytes. |
| `SAVE slot expected_revision` | Verify type-flow, argument references, return type, dependencies, depth and permissions, then append an immutable version. Zero creates an object. Existing signatures must match. |
| `REGISTER kind slot revision`, `UNREGISTER kind` | Bind an event kind to an event-to-void block version, reactivate an older version or remove its binding. Zero revision selects the latest. Queued work survives edits. |
| `STATUS`, `HANDLERS`, `INSPECT_JOB id`, `INSPECT_FILE id` | Read bounded numeric resources, event routes, exact metadata, name bytes and file contents. |
| `ABORT` | Discard the private draft. |
| `TX_BEGIN`, `TX_COMMIT`, `TX_ABORT` | Stage a series of edits and registrations. A refusal poisons the batch; abort discards every staged change. Events cannot observe a partial batch. |

The descriptor layout is `(slot, revision, input, output, required_caps, reads, writes, preconditions, verified, outcome, successful_invocations, dependency_count, [slot,revision]..., node_count, [node_length,node...]...)`. Every saved object has passed static verification. Its outcome is −1 before committed execution and zero after success. A failing event returns a refusal to the caller; an aborted event cannot advance durable object counters. Required capability bits, read/write domains and preconditions include pinned causal dependencies. Enqueued work is checked again when it actually runs. An empty nonvoid block may return the input when its type matches.

## Computational primitives

Types are void, integer, boolean, file, job, event and buffer. The verifier checks operands that refer to earlier typed nodes. Field IDs and other immediates have separate positions. `CONST` and `TRUE` create scalar values. `EVENT_FIELD`, `RESOURCE`, `FILE_FIELD` and `JOB_FIELD` expose observations. `EQ`, `LT`, `LE`, `AND` and `NOT` operate on values. `CALL` connects typed outputs to later operands; `CALL_IF`, `EACH_FILE` and `EACH_JOB` execute pinned blocks under generated guards.

`ENQUEUE` binds a file, work handle and priority to a new job. Its default cost is 10, memory requirement one and ready time the current tick. Synthetic external jobs can provide different estimates, priorities, deadlines and arrival distributions. `START_IF`, `DEFER_IF`, `CANCEL_IF` and `PRIORITY_IF` are individual guarded job operations. `MOVE_IF` rebinds a file to an authorized synthetic directory. `READ` reads an immutable buffer; `SAMPLE` takes a generated positive stride on a two-dimensional row-major byte buffer. `WRITE` creates a sibling with a numerical suffix and the supplied result bytes. A repeated write to the same derived sibling can update it. An unrelated file at the destination causes rollback. `PEER_MIN` and `PEER_MAX` reduce one numeric metadata field over rows that match another field. The equality field can be the exact content bytes. No reducer encodes an archive, duplicate or image-arrival policy.

A finite graph holds up to 64 nodes per block, 32 versions per handle and 256 saved versions per world. Per-event evaluation allows up to 16 call levels and 16,384 fuel units. There are limits of 128 files, 128 jobs, 64 KiB per payload, and 512 KiB of total file data. The host commits state, resource counters, derived bytes and completed work atomically. `dump` produces a binary property list with a SHA-256 integrity header. `mount` and `reopen` use a capability-authorized v3 SQLite volume and reject stale durable writers. The trusted producer and snapshot loader are outside the guest execution interface.

## Verification

The 12 device tests exercise typed probes, metadata, operand bounds, job pinning, queue preservation, competition under a limited budget, delayed and canceled jobs, internal completion delivery, whole-event rollback, duplicate-path refusal, draft ownership, durable stale-writer rejection and cold restart. A context-free Kimi K3.1 Pro review recommended testing reservation rollback, tie ordering, snapshot scans, version pinning, delegated capabilities and causal ordering. It received a generic architecture question through the local subscription with all tools, context discovery and persistent sessions disabled. The implementation and tests were checked locally. [Tests](test_device.py)
