# Binary protocol, revision 1

## Channels

One private session links a loopback browser, a trusted router, the QEMU guest and an explicitly configured score service. The browser sends ordinary human requests and user data over same-origin HTTP. A user selects actual field handles and one of three placement locations. GET /state reads the latest projection. POST /action submits a user event with the displayed revision. Confirmation must name the pending transaction. POST /voice accepts only bounded local WAV data. These are client controls and do not transport executable source. Keep all loopback endpoints private. Use SSH and authenticated Boat forwarding across host boundaries.

## Machine

COM2 carries a little-endian u32 magic 0x34325852 and a u32 count of 1–4096 followed by signed i32 words. No host pointer crosses the interface. A request begins with command, expected committed revision and transaction ID. Transaction zero is the committed workspace. Draft mutations use command = opcode + 256 × zero-based mutation index, with at most 96 mutations. A duplicate or missing mutation is stale. Begin, commit and abort are unsequenced. The socket is a strictly ordered channel with one outstanding request. No automatic replay of a lost write. Reconnect by reading state, discarding abandoned work and continuing at the observed revision.

| Command | Payload | Meaning |
|---|---|---|
| 0 | none | read state, ignoring version |
| 1 | none | start positive transaction |
| 2, 3 | none | confirm or abort matching draft |
| 4 | none | undo one durable generation, saving a new revision |
| 5 | zero or more handles | replace current selection |
| 6 | typed row | append and run active append callback atomically |
| 7 | none | invoke manually |
| 8 | YYYYMM | synchronize calendar |
| 10 | title[24] | set container title |
| 11 | handle, type, name[16] | add a field |
| 12 | mode, seed | open a replacement function |
| 13 | operation, argument | add one expression action |
| 14 | property, value | size 1–2 or position 0–2 |
| 15 | event, period | manual 0, append 1 or timer 2, period 1–86400 seconds |
| 16 | handle, name[16] | rename a field |
| 17 | none | remove function and subscription |
| 18 | comparison, threshold | bind red property, zero comparison clears it |

Names use printable ASCII characters represented as one i32 each and padded with zeros. Cells are integers, text[16] or dates. The reply contains status, revision, tx, column count, row count, selection bitmap, result flag, result, red flag, size, position, event, tape length and title[24]. Next come column triples (handle, type, name[16]), row-major cells with text handles, then mode, seed, comparison, threshold, month, timer count, period, undo availability and timer fault. Finally the operation pairs and text payloads in row order. Field types are 1 numeric, 2 text and 3 date. Status zero means success, 1–9 use the checked VM error vocabulary with 2 for stale identities, and 10 denotes storage failure.

The router materializes a typed directory from these words. Fixed IDs 1–12 cover the table, container, title, display, result, function, graph, subscription, timer, state, selection and invocation button. Column IDs start at 100. Records use negative row IDs. Revisions are workspace-wide. Scoped deltas compare values and dependencies independently of revision. The machine returns bounded snapshots and the session retains action changes. The model receives only the initial scoped context and subsequent choices and summaries. The private Boat relay reserves the singleton 2147483647 packet for client-requested restart outside the guest.

## Score service

Only a private loopback or SSH tunnel is supported. Authenticate with a random secret shared out of band. Header fields are little-endian byte count u32, kind u8 and message ID u64. Maximum input 65536 bytes. Kind 0 authenticates, 1 carries conditioning messages and alternative descriptions, 2 cancels the named in-flight decision, 3 returns one numerical choice and 4 reports a failure. The success payload is index i32, prefix tokens evaluated u32, reused tokens u32, milliseconds f64, candidate count u32 and that many (token i32, logit f32) pairs. The router checks request identity, dimensions, distinct IDs, finite scores and the argmax. It never interprets generated natural language as a program.
